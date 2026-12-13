//! The language prompt and the RNN-T decoder: `NeMo`'s `prompt_kernel`, `RNNTDecoder` (an
//! embedding and an LSTM prediction network) and `RNNTJoint`, decoded greedily.

use candle_core::{D, DType, Tensor};

use crate::config::{DecoderConfig, PromptConfig};
use crate::error::{Error, Result};
use crate::nn::{Linear, Weights};

/// Fuses the language prompt into every encoder frame: a one-hot vector concatenated with
/// the frame, then `Linear`, `ReLU`, `Linear` back to `d_model`.
///
/// The one-hot half of the first layer is a column of its weight, so the prompt becomes a
/// per-language bias instead of a concatenation.
pub struct Prompt {
    encoder_part: Linear,
    /// `[2 * d_model, num_prompts]`: the first layer's prompt columns.
    columns: Tensor,
    /// The first layer's bias, `[2 * d_model]`.
    bias: Tensor,
    second: Linear,
    num_prompts: usize,
}

impl Prompt {
    /// Loads `prompt_kernel.*`.
    ///
    /// # Errors
    /// If a tensor is missing or has another shape.
    pub fn load(w: &Weights, config: &PromptConfig, d_model: usize, dtype: DType) -> Result<Self> {
        let n = config.num_prompts;
        let hidden = 2 * d_model;
        let first = w.get("prompt_kernel.0.weight", &[hidden, d_model + n], DType::F32)?;
        let encoder_part = first
            .narrow(1, 0, d_model)?
            .to_dtype(dtype)?
            .t()?
            .contiguous()?;
        Ok(Self {
            encoder_part: Linear::from_parts(encoder_part, None, dtype),
            columns: first.narrow(1, d_model, n)?.contiguous()?,
            bias: w.get("prompt_kernel.0.bias", &[hidden], DType::F32)?,
            second: Linear::load(w, "prompt_kernel.2", hidden, d_model, true, dtype)?,
            num_prompts: n,
        })
    }

    /// Applies prompt `index` to the encoder output (`[1, frames, d_model]`, `f32`).
    ///
    /// # Errors
    /// If `index` is out of range, or on a shape error.
    pub fn forward(&self, encoded: &Tensor, index: usize) -> Result<Tensor> {
        if index >= self.num_prompts {
            return Err(Error::Config(format!(
                "prompt {index} of {}",
                self.num_prompts
            )));
        }
        let bias = (self.columns.narrow(1, index, 1)?.squeeze(1)? + &self.bias)?;
        let hidden = self
            .encoder_part
            .forward(encoded)?
            .broadcast_add(&bias)?
            .relu()?;
        self.second.forward(&hidden)
    }
}

/// One LSTM layer, `PyTorch`'s gate order (input, forget, cell, output).
struct LstmLayer {
    input: Linear,
    hidden: Linear,
}

/// The LSTM state of every layer: hidden and cell, `[1, pred_hidden]` each.
#[derive(Clone)]
struct State {
    h: Vec<Tensor>,
    c: Vec<Tensor>,
}

/// Where greedy decoding stands after the tokens emitted so far: the prediction network's
/// state and its projected output for the last token. Carrying it from one chunk to the next
/// continues decoding as if the chunks were one utterance, like `NeMo`'s label-looping
/// decoder's `prev_batched_state`.
#[derive(Clone)]
pub struct DecoderState {
    lstm: State,
    prediction: Tensor,
}

/// The RNN-T prediction and joint networks, with greedy decoding.
pub struct Decoder {
    config: DecoderConfig,
    embedding: Tensor,
    lstm: Vec<LstmLayer>,
    joint_encoder: Linear,
    joint_prediction: Linear,
    joint_out: Linear,
}

impl Decoder {
    /// Loads `decoder.*` and `joint.*`, all in `f32`: the decoder is small and runs one
    /// token at a time.
    ///
    /// # Errors
    /// If a tensor is missing or has another shape.
    pub fn load(w: &Weights, config: &DecoderConfig, d_model: usize) -> Result<Self> {
        let (hidden, joint, f32) = (config.pred_hidden, config.joint_hidden, DType::F32);
        let classes = config.vocabulary.len() + 1;
        let lstm = (0..config.pred_layers)
            .map(|layer| {
                let prefix = "decoder.prediction.dec_rnn.lstm";
                let gates = 4 * hidden;
                let input_weight = w.get(
                    &format!("{prefix}.weight_ih_l{layer}"),
                    &[gates, hidden],
                    f32,
                )?;
                let recurrent_weight = w.get(
                    &format!("{prefix}.weight_hh_l{layer}"),
                    &[gates, hidden],
                    f32,
                )?;
                let input_bias = w.get(&format!("{prefix}.bias_ih_l{layer}"), &[gates], f32)?;
                let recurrent_bias = w.get(&format!("{prefix}.bias_hh_l{layer}"), &[gates], f32)?;
                Ok(LstmLayer {
                    input: Linear::from_parts(
                        input_weight.t()?.contiguous()?,
                        Some((input_bias + recurrent_bias)?),
                        f32,
                    ),
                    hidden: Linear::from_parts(recurrent_weight.t()?.contiguous()?, None, f32),
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            config: config.clone(),
            embedding: w.get("decoder.prediction.embed.weight", &[classes, hidden], f32)?,
            lstm,
            joint_encoder: Linear::load(w, "joint.enc", d_model, joint, true, f32)?,
            joint_prediction: Linear::load(w, "joint.pred", hidden, joint, true, f32)?,
            joint_out: Linear::load(w, "joint.joint_net.2", joint, classes, true, f32)?,
        })
    }

    /// One prediction network step from `input` (`[1, pred_hidden]`).
    fn step(&self, input: &Tensor, state: Option<&State>) -> Result<(Tensor, State)> {
        let device = input.device();
        let h_size = self.config.pred_hidden;
        let mut x = input.clone();
        let mut next = State {
            h: Vec::with_capacity(self.lstm.len()),
            c: Vec::with_capacity(self.lstm.len()),
        };
        for (l, layer) in self.lstm.iter().enumerate() {
            let zeros = || Tensor::zeros((1, h_size), DType::F32, device);
            let (hidden, cell) = match state {
                Some(s) => (
                    s.h.get(l)
                        .cloned()
                        .ok_or_else(|| Error::Config("LSTM state".into()))?,
                    s.c.get(l)
                        .cloned()
                        .ok_or_else(|| Error::Config("LSTM state".into()))?,
                ),
                None => (zeros()?, zeros()?),
            };
            let gates = (layer.input.forward(&x)? + layer.hidden.forward(&hidden)?)?;
            let gate = |index: usize| gates.narrow(D::Minus1, index * h_size, h_size);
            let sigmoid = candle_nn::ops::sigmoid;
            let (input_gate, forget_gate) = (sigmoid(&gate(0)?)?, sigmoid(&gate(1)?)?);
            let (candidate, output_gate) = (gate(2)?.tanh()?, sigmoid(&gate(3)?)?);
            let cell = ((forget_gate * cell)? + (input_gate * candidate)?)?;
            let hidden = (output_gate * cell.tanh()?)?;
            x = hidden.clone();
            next.h.push(hidden);
            next.c.push(cell);
        }
        Ok((x, next))
    }

    /// Greedy RNN-T decoding of the prompted encoder output (`[1, frames, d_model]`):
    /// per frame, emit tokens until the joint network predicts blank or
    /// `max_symbols_per_step` were emitted. Returns each token with the encoder frame it
    /// was emitted at.
    ///
    /// # Errors
    /// On a shape or device error.
    pub fn greedy(&self, encoded: &Tensor) -> Result<Vec<(u32, usize)>> {
        let mut state = self.start(encoded.device())?;
        self.greedy_from(encoded, &mut state)
    }

    /// The state before the first token: the start symbol is blank, whose (padding)
    /// embedding is all zeros.
    ///
    /// # Errors
    /// On a device error.
    pub fn start(&self, device: &candle_core::Device) -> Result<DecoderState> {
        let start = Tensor::zeros((1, self.config.pred_hidden), DType::F32, device)?;
        let (g, lstm) = self.step(&start, None)?;
        Ok(DecoderState {
            prediction: self.joint_prediction.forward(&g)?,
            lstm,
        })
    }

    /// Like [`Decoder::greedy`], continuing from `state` and leaving it after the last
    /// token. Frames are numbered from the first of `encoded`.
    ///
    /// # Errors
    /// On a shape or device error.
    pub fn greedy_from(
        &self,
        encoded: &Tensor,
        state: &mut DecoderState,
    ) -> Result<Vec<(u32, usize)>> {
        let mut tokens = Vec::new();
        if encoded.dim(1)? == 0 {
            return Ok(tokens);
        }
        let blank = self.config.blank();
        let frames = self.joint_encoder.forward(&encoded.squeeze(0)?)?;
        for t in 0..frames.dim(0)? {
            let frame = frames.narrow(0, t, 1)?;
            for _ in 0..self.config.max_symbols_per_step {
                let logits = self
                    .joint_out
                    .forward(&(&frame + &state.prediction)?.relu()?)?;
                let token = logits.argmax(D::Minus1)?.squeeze(0)?.to_scalar::<u32>()?;
                if token as usize == blank {
                    break;
                }
                tokens.push((token, t));
                let embedded = self.embedding.narrow(0, token as usize, 1)?;
                let (g, lstm) = self.step(&embedded, Some(&state.lstm))?;
                state.prediction = self.joint_prediction.forward(&g)?;
                state.lstm = lstm;
            }
        }
        Ok(tokens)
    }

    /// A token's text: its `SentencePiece` piece, with the word-start mark `▁` as a space.
    /// Empty for ids outside the vocabulary.
    #[must_use]
    pub fn piece(&self, token: u32) -> String {
        self.config
            .vocabulary
            .get(token as usize)
            .map(|p| p.replace('\u{2581}', " "))
            .unwrap_or_default()
    }

    /// Joins the tokens' pieces into text.
    #[must_use]
    pub fn detokenize(&self, tokens: &[u32]) -> String {
        let text: String = tokens.iter().map(|&t| self.piece(t)).collect();
        text.trim_start().to_owned()
    }
}
