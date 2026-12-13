//! The whole model: frontend, encoder, language prompt and decoder.

use std::path::Path;

use candle_core::{DType, Device, Tensor};

use crate::config::ModelConfig;
use crate::convert::{CONFIG_FILE, WEIGHTS_FILE};
use crate::decoder::{Decoder, Prompt};
use crate::encoder::{Encoder, EncoderTrace};
use crate::error::Result;
use crate::features::{Features, Frontend};
use crate::nn::Weights;

/// A transcription.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Transcript {
    /// The text, with punctuation and capitalization.
    pub text: String,
    /// The token ids it was decoded from.
    pub tokens: Vec<u32>,
}

/// Every intermediate result of a transcription, to compare against `NeMo`.
pub struct Trace {
    /// The log-mel features.
    pub features: Features,
    /// The encoder's intermediate results.
    pub encoder: EncoderTrace,
    /// The encoder output after the language prompt: `[1, frames, d_model]`.
    pub prompted: Tensor,
    /// The decoded result.
    pub transcript: Transcript,
}

/// Nemotron-Labs-Unified-ASR, loaded from a converted model directory.
pub struct Model {
    config: ModelConfig,
    frontend: Frontend,
    encoder: Encoder,
    prompt: Prompt,
    decoder: Decoder,
    device: Device,
}

impl Model {
    /// Loads `config.json` and `model.safetensors` from `dir` onto `device`. `dtype` is the
    /// dtype of the encoder's matrix multiplications (`F16` on a GPU, `F32` for reference
    /// accuracy); everything else runs in `f32`.
    ///
    /// # Errors
    /// If a file is missing or doesn't match this implementation.
    pub fn load(dir: &Path, device: &Device, dtype: DType) -> Result<Self> {
        let config = ModelConfig::load(&dir.join(CONFIG_FILE))?;
        let weights = Weights::load(&dir.join(WEIGHTS_FILE), device)?;
        let f = &config.frontend;
        let bins = f.n_fft / 2 + 1;
        let window = weights
            .get("frontend.window", &[f.window_length], DType::F32)?
            .to_vec1::<f32>()?;
        let filterbank = weights
            .get("frontend.filterbank", &[f.n_mels, bins], DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let frontend = Frontend::new(f.clone(), &window, filterbank)?;
        let encoder = Encoder::load(&weights, &config.encoder, dtype, device)?;
        let prompt = Prompt::load(&weights, &config.prompt, config.encoder.d_model, dtype)?;
        let decoder = Decoder::load(&weights, &config.decoder, config.encoder.d_model)?;
        tracing::info!(dir = %dir.display(), ?device, ?dtype, "loaded the model");
        Ok(Self {
            config,
            frontend,
            encoder,
            prompt,
            decoder,
            device: device.clone(),
        })
    }

    /// The model's configuration.
    #[must_use]
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Transcribes `samples` (mono, at [`ModelConfig::sample_rate`], in [-1, 1]) spoken in
    /// `language` (`de`, `en-US`, ... or `auto`).
    ///
    /// # Errors
    /// If the language is unknown, the audio too short, or a device error occurs.
    pub fn transcribe(&self, samples: &[f32], language: &str) -> Result<Transcript> {
        let prompt = self.config.prompt_index(language)?;
        let features = self.frontend.compute(samples)?;
        let encoded = self
            .encoder
            .forward(&self.features_tensor(&features)?, features.valid)?;
        let prompted = self.prompt.forward(&encoded, prompt)?;
        let tokens = self.decoder.greedy(&prompted)?;
        Ok(Transcript {
            text: self.decoder.detokenize(&tokens),
            tokens,
        })
    }

    /// Like [`Model::transcribe`], keeping every intermediate result.
    ///
    /// # Errors
    /// Like [`Model::transcribe`].
    pub fn trace(&self, samples: &[f32], language: &str) -> Result<Trace> {
        let prompt = self.config.prompt_index(language)?;
        let features = self.frontend.compute(samples)?;
        let (encoded, encoder_trace) = self
            .encoder
            .trace(&self.features_tensor(&features)?, features.valid)?;
        let prompted = self.prompt.forward(&encoded, prompt)?;
        let tokens = self.decoder.greedy(&prompted)?;
        Ok(Trace {
            features,
            encoder: encoder_trace,
            prompted,
            transcript: Transcript {
                text: self.decoder.detokenize(&tokens),
                tokens,
            },
        })
    }

    fn features_tensor(&self, features: &Features) -> Result<Tensor> {
        Ok(Tensor::from_slice(
            &features.data,
            (1, features.n_mels, features.frames),
            &self.device,
        )?)
    }
}
