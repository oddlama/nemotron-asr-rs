//! The `FastConformer` encoder: `dw_striding` convolutional subsampling, then Conformer layers
//! with Transformer-XL style relative positional attention (`NeMo`'s `ConformerEncoder`), with
//! full context (offline) or chunked attention (`chunked_limited_with_rc`, for streaming).

use candle_core::{D, DType, Device, Tensor};

use crate::config::EncoderConfig;
use crate::error::{Error, Result};
use crate::nn::{DepthwiseConv1d, LayerNorm, Linear, Weights, glu};
use crate::stream::StreamConfig;

/// The encoder's output for one utterance, and what came before it, for verification.
pub struct EncoderTrace {
    /// After the subsampling: `[1, frames, d_model]`.
    pub subsampled: Tensor,
    /// After each Conformer layer: `[1, frames, d_model]`.
    pub layers: Vec<Tensor>,
}

/// The `FastConformer` encoder.
pub struct Encoder {
    config: EncoderConfig,
    subsampling: Subsampling,
    layers: Vec<ConformerLayer>,
    device: Device,
}

impl Encoder {
    /// Loads the encoder's weights (`encoder.*`).
    ///
    /// # Errors
    /// If a tensor is missing or has another shape.
    pub fn load(
        w: &Weights,
        config: &EncoderConfig,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let subsampling = Subsampling::load(w, config, dtype)?;
        let layers = (0..config.n_layers)
            .map(|i| ConformerLayer::load(w, &format!("encoder.layers.{i}"), config, dtype))
            .collect::<Result<_>>()?;
        Ok(Self {
            config: config.clone(),
            subsampling,
            layers,
            device: device.clone(),
        })
    }

    /// Encodes features (`[1, feat_in, frames]`, `f32`) of which `valid` frames hold audio.
    /// Returns `[1, encoded_frames, d_model]`.
    ///
    /// # Errors
    /// On a shape or device error.
    pub fn forward(&self, features: &Tensor, valid: usize) -> Result<Tensor> {
        self.run(features, valid, None, None)
    }

    /// Like [`Encoder::forward`], with the chunked attention the model was trained with for
    /// streaming: the frames are grouped in chunks of `context.chunk` from the first, and each
    /// frame sees its chunk, `context.left` frames before it and `context.right` after it.
    ///
    /// # Errors
    /// On a shape or device error.
    pub fn forward_chunked(
        &self,
        features: &Tensor,
        valid: usize,
        context: StreamConfig,
    ) -> Result<Tensor> {
        self.run(features, valid, Some(context), None)
    }

    /// Like [`Encoder::forward`], also returning every intermediate result.
    ///
    /// # Errors
    /// On a shape or device error.
    pub fn trace(&self, features: &Tensor, valid: usize) -> Result<(Tensor, EncoderTrace)> {
        let mut trace = EncoderTrace {
            subsampled: Tensor::zeros(0, DType::F32, &self.device)?,
            layers: Vec::with_capacity(self.layers.len()),
        };
        let out = self.run(features, valid, None, Some(&mut trace))?;
        Ok((out, trace))
    }

    fn run(
        &self,
        features: &Tensor,
        valid: usize,
        context: Option<StreamConfig>,
        mut trace: Option<&mut EncoderTrace>,
    ) -> Result<Tensor> {
        let mut x = self.subsampling.forward(features, valid)?;
        if let Some(t) = trace.as_deref_mut() {
            t.subsampled = x.clone();
        }
        let frames = x.dim(1)?;
        if self.config.xscaling {
            #[allow(clippy::cast_precision_loss)]
            let scale = (self.config.d_model as f64).sqrt();
            x = (x * scale)?;
        }
        let pos_emb = relative_positions(frames, self.config.d_model, &self.device)?;
        let mask = context
            .map(|c| chunked_mask(frames, c, &self.device))
            .transpose()?;
        for layer in &self.layers {
            x = layer.forward(&x, &pos_emb, mask.as_ref())?;
            if let Some(t) = trace.as_deref_mut() {
                t.layers.push(x.clone());
            }
        }
        Ok(x)
    }
}

/// `dw_striding` subsampling: a full 3x3 stride-2 convolution, then depthwise-separable
/// stride-2 stages, each followed by `ReLU`, then a linear layer over channels x frequency.
struct Subsampling {
    first: Conv2d,
    stages: Vec<(Conv2d, Conv2d)>,
    out: Linear,
}

/// A 2-D convolution with its bias, in the compute dtype.
struct Conv2d {
    weight: Tensor,
    bias: Tensor,
    stride: usize,
    padding: usize,
    groups: usize,
    dtype: DType,
}

impl Conv2d {
    fn load(
        w: &Weights,
        prefix: &str,
        shape: &[usize],
        stride: usize,
        padding: usize,
        groups: usize,
        dtype: DType,
    ) -> Result<Self> {
        let out = *shape
            .first()
            .ok_or_else(|| Error::Config("empty conv shape".into()))?;
        Ok(Self {
            weight: w.get(&format!("{prefix}.weight"), shape, dtype)?,
            bias: w
                .get(&format!("{prefix}.bias"), &[out], DType::F32)?
                .reshape((1, out, 1, 1))?,
            stride,
            padding,
            groups,
            dtype,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = x
            .to_dtype(self.dtype)?
            .conv2d(&self.weight, self.padding, self.stride, 1, self.groups)?
            .to_dtype(DType::F32)?;
        Ok(y.broadcast_add(&self.bias)?)
    }
}

/// Output length of a 3x3, stride-2, padding-1 convolution along time, as `NeMo` computes it.
fn strided_length(length: usize) -> usize {
    (length + 2 - 3) / 2 + 1
}

/// Zeroes the frames from `valid` on in `[batch, channels, time, freq]`, like `NeMo`'s
/// `MaskedConvSequential`. A frame past the end can still reach the last valid output
/// frame of the next strided convolution, so this matters for exact results.
fn mask_time(x: &Tensor, valid: usize) -> Result<Tensor> {
    let time = x.dim(2)?;
    if valid >= time {
        return Ok(x.clone());
    }
    let keep = x.narrow(2, 0, valid)?;
    let zeros = Tensor::zeros(
        keep.dims()
            .iter()
            .enumerate()
            .map(|(i, &d)| if i == 2 { time - valid } else { d })
            .collect::<Vec<_>>(),
        x.dtype(),
        x.device(),
    )?;
    Ok(Tensor::cat(&[keep, zeros], 2)?)
}

impl Subsampling {
    fn load(w: &Weights, c: &EncoderConfig, dtype: DType) -> Result<Self> {
        let ch = c.subsampling_channels;
        let stages = c.subsampling_factor.trailing_zeros() as usize;
        let first = Conv2d::load(
            w,
            "encoder.pre_encode.conv.0",
            &[ch, 1, 3, 3],
            2,
            1,
            1,
            dtype,
        )?;
        // NeMo's Sequential: conv.0, ReLU, then (depthwise, pointwise, ReLU) per stage.
        let stages = (1..stages)
            .map(|s| {
                let depthwise = 2 + 3 * (s - 1);
                Ok((
                    Conv2d::load(
                        w,
                        &format!("encoder.pre_encode.conv.{depthwise}"),
                        &[ch, 1, 3, 3],
                        2,
                        1,
                        ch,
                        dtype,
                    )?,
                    Conv2d::load(
                        w,
                        &format!("encoder.pre_encode.conv.{}", depthwise + 1),
                        &[ch, ch, 1, 1],
                        1,
                        0,
                        1,
                        dtype,
                    )?,
                ))
            })
            .collect::<Result<_>>()?;
        let mut freq = c.feat_in;
        for _ in 0..c.subsampling_factor.trailing_zeros() {
            freq = strided_length(freq);
        }
        let out = Linear::load(
            w,
            "encoder.pre_encode.out",
            ch * freq,
            c.d_model,
            true,
            dtype,
        )?;
        Ok(Self { first, stages, out })
    }

    /// `[1, feat_in, frames]` features to `[1, subsampled_frames, d_model]`, cut to the
    /// frames that hold audio.
    fn forward(&self, features: &Tensor, valid: usize) -> Result<Tensor> {
        let x = features.transpose(1, 2)?.unsqueeze(1)?;
        let mut length = valid;
        let x = mask_time(&x, length)?;
        let mut x = self.first.forward(&x)?;
        length = strided_length(length);
        x = mask_time(&x.relu()?, length)?;
        for (depthwise, pointwise) in &self.stages {
            x = depthwise.forward(&x)?;
            length = strided_length(length);
            x = mask_time(&x, length)?;
            x = mask_time(&pointwise.forward(&x)?.relu()?, length)?;
        }
        let (batch, channels, time, freq) = x.dims4()?;
        let x = x.transpose(1, 2)?.reshape((batch, time, channels * freq))?;
        let x = self.out.forward(&x)?;
        Ok(x.narrow(1, 0, length.min(time))?)
    }
}

/// `NeMo`'s `chunked_limited_with_rc` attention mask over `frames` frames, as an additive
/// `[1, 1, frames, frames]` bias: frame `i` in chunk `k = i / chunk` sees the frames from
/// `k * chunk - left` to `k * chunk + chunk - 1 + right`; the others get `-inf`, so their
/// attention weight is exactly zero, as after `NeMo`'s `masked_fill`.
fn chunked_mask(frames: usize, context: StreamConfig, device: &Device) -> Result<Tensor> {
    let chunk = context.chunk.max(1);
    let mut mask = vec![f32::NEG_INFINITY; frames * frames];
    for (i, row) in mask.chunks_exact_mut(frames).enumerate() {
        let start = i / chunk * chunk;
        let first = start.saturating_sub(context.left);
        let last = (start + chunk - 1 + context.right).min(frames - 1);
        if let Some(visible) = row.get_mut(first..=last) {
            visible.fill(0.0);
        }
    }
    Ok(Tensor::from_vec(mask, (1, 1, frames, frames), device)?)
}

/// Sinusoidal encodings of the relative positions `frames - 1` down to `-(frames - 1)`:
/// `[1, 2 * frames - 1, d_model]`, computed in `f32` like `NeMo`'s `RelPositionalEncoding`.
fn relative_positions(frames: usize, d_model: usize, device: &Device) -> Result<Tensor> {
    let n = 2 * frames - 1;
    #[allow(clippy::cast_precision_loss)]
    let scale = -(10000f32.ln() / d_model as f32);
    #[allow(clippy::cast_precision_loss)]
    let div: Vec<f32> = (0..d_model)
        .step_by(2)
        .map(|i| (i as f32 * scale).exp())
        .collect();
    let mut pe = vec![0f32; n * d_model];
    for (m, row) in pe.chunks_exact_mut(d_model).enumerate() {
        #[allow(clippy::cast_precision_loss)]
        let position = (frames as f32 - 1.0) - m as f32;
        for (pair, &d) in row.as_chunks_mut::<2>().0.iter_mut().zip(&div) {
            let [sin, cos] = pair;
            *sin = (position * d).sin();
            *cos = (position * d).cos();
        }
    }
    Ok(Tensor::from_vec(pe, (1, n, d_model), device)?)
}

/// A Conformer layer: half feed-forward, attention, convolution, half feed-forward, norm.
struct ConformerLayer {
    norm_ff1: LayerNorm,
    ff1: FeedForward,
    norm_att: LayerNorm,
    attention: RelPositionAttention,
    norm_conv: LayerNorm,
    conv: ConvModule,
    norm_ff2: LayerNorm,
    ff2: FeedForward,
    norm_out: LayerNorm,
}

impl ConformerLayer {
    fn load(w: &Weights, p: &str, c: &EncoderConfig, dtype: DType) -> Result<Self> {
        let (d, eps) = (c.d_model, c.layer_norm_epsilon);
        Ok(Self {
            norm_ff1: LayerNorm::load(w, &format!("{p}.norm_feed_forward1"), d, eps)?,
            ff1: FeedForward::load(
                w,
                &format!("{p}.feed_forward1"),
                d,
                d * c.ff_expansion,
                dtype,
            )?,
            norm_att: LayerNorm::load(w, &format!("{p}.norm_self_att"), d, eps)?,
            attention: RelPositionAttention::load(
                w,
                &format!("{p}.self_attn"),
                d,
                c.n_heads,
                dtype,
            )?,
            norm_conv: LayerNorm::load(w, &format!("{p}.norm_conv"), d, eps)?,
            conv: ConvModule::load(w, &format!("{p}.conv"), d, c.conv_kernel_size, dtype)?,
            norm_ff2: LayerNorm::load(w, &format!("{p}.norm_feed_forward2"), d, eps)?,
            ff2: FeedForward::load(
                w,
                &format!("{p}.feed_forward2"),
                d,
                d * c.ff_expansion,
                dtype,
            )?,
            norm_out: LayerNorm::load(w, &format!("{p}.norm_out"), d, eps)?,
        })
    }

    fn forward(&self, x: &Tensor, pos_emb: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let x = (x + (self.ff1.forward(&self.norm_ff1.forward(x)?)? * 0.5)?)?;
        let x = (&x
            + self
                .attention
                .forward(&self.norm_att.forward(&x)?, pos_emb, mask)?)?;
        let x = (&x + self.conv.forward(&self.norm_conv.forward(&x)?)?)?;
        let x = (&x + (self.ff2.forward(&self.norm_ff2.forward(&x)?)? * 0.5)?)?;
        self.norm_out.forward(&x)
    }
}

/// Linear, Swish, linear.
struct FeedForward {
    linear1: Linear,
    linear2: Linear,
}

impl FeedForward {
    fn load(w: &Weights, p: &str, d: usize, hidden: usize, dtype: DType) -> Result<Self> {
        Ok(Self {
            linear1: Linear::load(w, &format!("{p}.linear1"), d, hidden, true, dtype)?,
            linear2: Linear::load(w, &format!("{p}.linear2"), hidden, d, true, dtype)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.linear2
            .forward(&candle_nn::ops::silu(&self.linear1.forward(x)?)?)
    }
}

/// Multi-head attention with relative positional encodings and untied content and
/// position biases (Transformer-XL, section 3.3). The scores are computed in `f32`, as
/// `NeMo` does even under half-precision autocast.
struct RelPositionAttention {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    pos: Linear,
    bias_u: Tensor,
    bias_v: Tensor,
    heads: usize,
    head_dim: usize,
}

impl RelPositionAttention {
    fn load(w: &Weights, p: &str, d: usize, heads: usize, dtype: DType) -> Result<Self> {
        let head_dim = d / heads;
        Ok(Self {
            q: Linear::load(w, &format!("{p}.linear_q"), d, d, true, dtype)?,
            k: Linear::load(w, &format!("{p}.linear_k"), d, d, true, dtype)?,
            v: Linear::load(w, &format!("{p}.linear_v"), d, d, true, dtype)?,
            out: Linear::load(w, &format!("{p}.linear_out"), d, d, true, dtype)?,
            pos: Linear::load(w, &format!("{p}.linear_pos"), d, d, false, dtype)?,
            bias_u: w
                .get(&format!("{p}.pos_bias_u"), &[heads, head_dim], DType::F32)?
                .reshape((1, heads, 1, head_dim))?,
            bias_v: w
                .get(&format!("{p}.pos_bias_v"), &[heads, head_dim], DType::F32)?
                .reshape((1, heads, 1, head_dim))?,
            heads,
            head_dim,
        })
    }

    /// `[batch, time, d]` to `[batch, heads, time, head_dim]`.
    fn split_heads(&self, x: &Tensor) -> Result<Tensor> {
        let (batch, time, _) = x.dims3()?;
        Ok(x.reshape((batch, time, self.heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?)
    }

    /// `mask` is an additive `[1, 1, time, time]` bias on the scores, if any.
    fn forward(&self, x: &Tensor, pos_emb: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let (batch, time, width) = x.dims3()?;
        let query = self.split_heads(&self.q.forward(x)?)?;
        let key = self.split_heads(&self.k.forward(x)?)?;
        let value = self.split_heads(&self.v.forward(x)?)?;
        let positions = self.split_heads(&self.pos.forward(pos_emb)?)?;
        // Transformer-XL's terms (a) + (c) against the keys, (b) + (d) against the positions.
        let by_content = query.broadcast_add(&self.bias_u)?.matmul(&key.t()?)?;
        let by_position = rel_shift(&query.broadcast_add(&self.bias_v)?.matmul(&positions.t()?)?)?
            .narrow(D::Minus1, 0, time)?;
        #[allow(clippy::cast_precision_loss)]
        let mut scores = ((by_content + by_position)? / (self.head_dim as f64).sqrt())?;
        if let Some(mask) = mask {
            scores = scores.broadcast_add(mask)?;
        }
        let attention = candle_nn::ops::softmax_last_dim(&scores)?;
        let context = attention
            .matmul(&value)?
            .transpose(1, 2)?
            .reshape((batch, time, width))?;
        self.out.forward(&context)
    }
}

/// Transformer-XL's relative shift: row `i` of `[b, h, t, 2t - 1]` scores against
/// positions `t - 1 .. -(t - 1)` becomes row `i` against keys, by padding a zero column,
/// reshaping and dropping the first row.
fn rel_shift(x: &Tensor) -> Result<Tensor> {
    let (batch, heads, time, positions) = x.dims4()?;
    let x = x
        .pad_with_zeros(3, 1, 0)?
        .reshape((batch, heads, positions + 1, time))?;
    Ok(x.narrow(2, 1, positions)?
        .contiguous()?
        .reshape((batch, heads, time, positions))?)
}

/// Pointwise convolution to twice the width, GLU, depthwise convolution (its batch norm
/// folded in at conversion), Swish, pointwise convolution.
struct ConvModule {
    pointwise1: Linear,
    depthwise: DepthwiseConv1d,
    pointwise2: Linear,
}

impl ConvModule {
    fn load(w: &Weights, p: &str, d: usize, kernel: usize, dtype: DType) -> Result<Self> {
        let weight = w.get(
            &format!("{p}.depthwise_conv.weight"),
            &[d, 1, kernel],
            DType::F32,
        )?;
        let bias = w.get(&format!("{p}.depthwise_conv.bias"), &[d], DType::F32)?;
        Ok(Self {
            pointwise1: Linear::load_pointwise(
                w,
                &format!("{p}.pointwise_conv1"),
                d,
                2 * d,
                dtype,
            )?,
            depthwise: DepthwiseConv1d::new(&weight, bias)?,
            pointwise2: Linear::load_pointwise(w, &format!("{p}.pointwise_conv2"), d, d, dtype)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = glu(&self.pointwise1.forward(x)?)?;
        let x = candle_nn::ops::silu(&self.depthwise.forward(&x)?)?;
        self.pointwise2.forward(&x)
    }
}
