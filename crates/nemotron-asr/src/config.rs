//! The model's hyperparameters: read once from the `.nemo` archive's `model_config.yaml`
//! by [`ModelConfig::from_nemo_yaml`], then stored as `config.json` next to the converted
//! weights.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// The `NeMo` model class this implementation reproduces.
pub const NEMO_TARGET: &str =
    "nemo.collections.asr.models.rnnt_bpe_models_prompt.EncDecRNNTBPEModelWithPrompt";

/// Everything needed to build the model, in the converted model's `config.json`.
///
/// Only the architecture this crate implements is accepted: a `FastConformer` encoder with
/// `dw_striding` subsampling and relative positional attention, a language-prompt kernel,
/// and an RNN-T decoder with an LSTM prediction network.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelConfig {
    /// Sample rate the model expects, in Hz.
    pub sample_rate: u32,
    /// The log-mel frontend.
    pub frontend: FrontendConfig,
    /// The `FastConformer` encoder.
    pub encoder: EncoderConfig,
    /// The language-ID prompt fused into the encoder output.
    pub prompt: PromptConfig,
    /// The RNN-T prediction and joint networks.
    pub decoder: DecoderConfig,
}

/// The log-mel spectrogram frontend (`NeMo`'s `AudioToMelSpectrogramPreprocessor`).
///
/// The window and the mel filterbank themselves are stored with the weights.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrontendConfig {
    /// FFT size; the window is centered in it.
    pub n_fft: usize,
    /// Window length in samples.
    pub window_length: usize,
    /// Hop between frames in samples.
    pub hop_length: usize,
    /// Number of mel bins.
    pub n_mels: usize,
    /// Preemphasis coefficient.
    pub preemphasis: f32,
    /// Added before taking the log, to avoid log(0).
    pub log_guard: f32,
    /// Added to each bin's standard deviation in per-feature normalization.
    pub normalize_epsilon: f32,
}

/// The `FastConformer` encoder.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EncoderConfig {
    /// Number of mel features in.
    pub feat_in: usize,
    /// Model width.
    pub d_model: usize,
    /// Number of Conformer layers.
    pub n_layers: usize,
    /// Attention heads per layer.
    pub n_heads: usize,
    /// Feed-forward hidden size as a multiple of `d_model`.
    pub ff_expansion: usize,
    /// Kernel size of the depthwise convolution in each layer's convolution module.
    pub conv_kernel_size: usize,
    /// Channels of the convolutional subsampling.
    pub subsampling_channels: usize,
    /// Time reduction of the subsampling (a power of two; one stride-2 stage per factor).
    pub subsampling_factor: usize,
    /// Whether the subsampled input is scaled by `sqrt(d_model)`.
    pub xscaling: bool,
    /// Epsilon of every layer norm.
    pub layer_norm_epsilon: f32,
}

/// The language-ID prompt: a one-hot vector per frame, concatenated with the encoder output
/// and projected back to `d_model`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptConfig {
    /// Size of the one-hot prompt vector.
    pub num_prompts: usize,
    /// Language codes (`de`, `de-DE`, `auto`, ...) and their prompt index.
    pub languages: BTreeMap<String, usize>,
}

/// The RNN-T decoder: an LSTM prediction network and a joint network.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecoderConfig {
    /// Hidden size of the prediction network.
    pub pred_hidden: usize,
    /// LSTM layers in the prediction network.
    pub pred_layers: usize,
    /// Hidden size of the joint network.
    pub joint_hidden: usize,
    /// `SentencePiece` pieces, by token id. The blank token is `vocabulary.len()`.
    pub vocabulary: Vec<String>,
    /// Most tokens emitted for one encoder frame in greedy decoding.
    pub max_symbols_per_step: usize,
}

impl DecoderConfig {
    /// Token id of the RNN-T blank.
    #[must_use]
    pub fn blank(&self) -> usize {
        self.vocabulary.len()
    }
}

impl ModelConfig {
    /// Reads a converted model's `config.json`.
    ///
    /// # Errors
    /// If the file can't be read or isn't a valid config.
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| Error::io("reading", path, e))?;
        serde_json::from_str(&text).map_err(|e| Error::Config(format!("{}: {e}", path.display())))
    }

    /// Writes this config as JSON.
    ///
    /// # Errors
    /// If the file can't be written.
    pub fn save(&self, path: &Path) -> Result<()> {
        let text = serde_json::to_string_pretty(self).map_err(|e| Error::Config(e.to_string()))?;
        std::fs::write(path, text).map_err(|e| Error::io("writing", path, e))
    }

    /// Builds the config from a `.nemo` archive's `model_config.yaml`, refusing anything this
    /// implementation doesn't reproduce exactly.
    ///
    /// # Errors
    /// If the YAML doesn't parse, or describes a different architecture.
    pub fn from_nemo_yaml(yaml: &str) -> Result<Self> {
        let n: nemo::Config = serde_saphyr::from_str(yaml)
            .map_err(|e| Error::Config(format!("model_config.yaml: {e}")))?;
        n.validate()?;
        let p = &n.preprocessor;
        let seconds_to_samples = |s: f64| {
            let samples = s * f64::from(p.sample_rate);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let rounded = samples.round() as usize;
            rounded
        };
        Ok(Self {
            sample_rate: n.sample_rate,
            frontend: FrontendConfig {
                n_fft: p.n_fft,
                window_length: seconds_to_samples(p.window_size),
                hop_length: seconds_to_samples(p.window_stride),
                n_mels: p.features,
                // NeMo's FilterbankFeatures defaults, which this model's config doesn't override.
                preemphasis: 0.97,
                log_guard: 2f32.powi(-24),
                normalize_epsilon: 1e-5,
            },
            encoder: EncoderConfig {
                feat_in: n.encoder.feat_in,
                d_model: n.encoder.d_model,
                n_layers: n.encoder.n_layers,
                n_heads: n.encoder.n_heads,
                ff_expansion: n.encoder.ff_expansion_factor,
                conv_kernel_size: n.encoder.conv_kernel_size,
                subsampling_channels: n.encoder.subsampling_conv_channels,
                subsampling_factor: n.encoder.subsampling_factor,
                xscaling: n.encoder.xscaling,
                layer_norm_epsilon: 1e-5,
            },
            prompt: PromptConfig {
                num_prompts: n.model_defaults.num_prompts,
                languages: n.model_defaults.prompt_dictionary.clone(),
            },
            decoder: DecoderConfig {
                pred_hidden: n.decoder.prednet.pred_hidden,
                pred_layers: n.decoder.prednet.pred_rnn_layers,
                joint_hidden: n.joint.jointnet.joint_hidden,
                vocabulary: n.joint.vocabulary.clone(),
                max_symbols_per_step: n.decoding.greedy.max_symbols,
            },
        })
    }

    /// The prompt index for a language code (`de`, `en-US`, `auto`, ...).
    ///
    /// # Errors
    /// If the model has no prompt for it.
    pub fn prompt_index(&self, language: &str) -> Result<usize> {
        self.prompt
            .languages
            .get(language)
            .copied()
            .ok_or_else(|| Error::UnknownLanguage(language.to_owned()))
    }
}

/// The parts of `NeMo`'s `model_config.yaml` this crate reads.
mod nemo {
    use std::collections::BTreeMap;

    use serde::Deserialize;

    use crate::error::{Error, Result};

    #[derive(Deserialize)]
    pub(super) struct Config {
        pub sample_rate: u32,
        pub target: String,
        pub model_defaults: ModelDefaults,
        pub preprocessor: Preprocessor,
        pub encoder: Encoder,
        pub decoder: Decoder,
        pub joint: Joint,
        pub decoding: Decoding,
    }

    #[derive(Deserialize)]
    pub(super) struct ModelDefaults {
        pub enc_hidden: usize,
        pub num_prompts: usize,
        pub prompt_dictionary: BTreeMap<String, usize>,
    }

    #[derive(Deserialize)]
    pub(super) struct Preprocessor {
        pub sample_rate: u32,
        pub normalize: String,
        pub window_size: f64,
        pub window_stride: f64,
        pub window: String,
        pub features: usize,
        pub n_fft: usize,
        pub frame_splicing: usize,
        #[serde(default)]
        pub pad_to: usize,
    }

    #[derive(Deserialize)]
    pub(super) struct Encoder {
        pub feat_in: usize,
        pub n_layers: usize,
        pub d_model: usize,
        pub subsampling: String,
        pub subsampling_factor: usize,
        pub subsampling_conv_channels: usize,
        #[serde(default)]
        pub causal_downsampling: bool,
        pub ff_expansion_factor: usize,
        pub self_attention_model: String,
        pub n_heads: usize,
        pub xscaling: bool,
        pub untie_biases: bool,
        pub conv_kernel_size: usize,
        pub conv_norm_type: String,
    }

    #[derive(Deserialize)]
    pub(super) struct Decoder {
        pub prednet: Prednet,
        pub vocab_size: usize,
        pub blank_as_pad: bool,
    }

    #[derive(Deserialize)]
    pub(super) struct Prednet {
        pub pred_hidden: usize,
        pub pred_rnn_layers: usize,
    }

    #[derive(Deserialize)]
    pub(super) struct Joint {
        pub jointnet: Jointnet,
        pub num_classes: usize,
        pub vocabulary: Vec<String>,
    }

    #[derive(Deserialize)]
    pub(super) struct Jointnet {
        pub joint_hidden: usize,
        pub activation: String,
        pub encoder_hidden: usize,
        pub pred_hidden: usize,
    }

    #[derive(Deserialize)]
    pub(super) struct Decoding {
        pub greedy: Greedy,
    }

    #[derive(Deserialize)]
    pub(super) struct Greedy {
        pub max_symbols: usize,
    }

    fn require(ok: bool, what: impl FnOnce() -> String) -> Result<()> {
        if ok {
            Ok(())
        } else {
            Err(Error::Config(what()))
        }
    }

    impl Config {
        pub(super) fn validate(&self) -> Result<()> {
            let (p, e) = (&self.preprocessor, &self.encoder);
            require(self.target == super::NEMO_TARGET, || {
                format!("unsupported model class {}", self.target)
            })?;
            require(p.sample_rate == self.sample_rate, || {
                "preprocessor and model sample rates differ".into()
            })?;
            require(p.normalize == "per_feature", || {
                format!("normalize {:?} isn't per_feature", p.normalize)
            })?;
            require(p.window == "hann", || {
                format!("window {:?} isn't hann", p.window)
            })?;
            require(p.frame_splicing == 1 && p.pad_to == 0, || {
                "frame splicing and padding aren't supported".into()
            })?;
            require(p.features == e.feat_in, || {
                "preprocessor features != encoder feat_in".into()
            })?;
            require(
                e.subsampling == "dw_striding" && !e.causal_downsampling,
                || {
                    format!(
                        "subsampling {:?} (causal: {}) isn't dw_striding",
                        e.subsampling, e.causal_downsampling
                    )
                },
            )?;
            require(
                e.subsampling_factor.is_power_of_two() && e.subsampling_factor >= 2,
                || {
                    format!(
                        "subsampling factor {} isn't a power of two",
                        e.subsampling_factor
                    )
                },
            )?;
            require(
                e.self_attention_model == "rel_pos" && e.untie_biases,
                || "only rel_pos attention with untied biases is supported".into(),
            )?;
            require(e.conv_norm_type == "batch_norm", || {
                format!("conv norm {:?}", e.conv_norm_type)
            })?;
            require(e.d_model % e.n_heads == 0, || {
                "d_model isn't divisible by n_heads".into()
            })?;
            require(e.conv_kernel_size % 2 == 1, || {
                "the conv kernel size must be odd".into()
            })?;
            require(self.model_defaults.enc_hidden == e.d_model, || {
                "enc_hidden != d_model".into()
            })?;
            require(self.decoder.blank_as_pad, || {
                "only blank_as_pad decoders are supported".into()
            })?;
            require(self.joint.jointnet.activation == "relu", || {
                "only relu joint activations".into()
            })?;
            require(self.joint.jointnet.encoder_hidden == e.d_model, || {
                "joint encoder_hidden != d_model".into()
            })?;
            require(
                self.joint.jointnet.pred_hidden == self.decoder.prednet.pred_hidden,
                || "joint pred_hidden != decoder pred_hidden".into(),
            )?;
            require(
                self.joint.num_classes == self.decoder.vocab_size
                    && self.joint.vocabulary.len() == self.joint.num_classes,
                || "vocabulary sizes disagree".into(),
            )?;
            require(
                self.model_defaults
                    .prompt_dictionary
                    .values()
                    .all(|&i| i < self.model_defaults.num_prompts),
                || "a prompt index is out of range".into(),
            )
        }
    }
}
