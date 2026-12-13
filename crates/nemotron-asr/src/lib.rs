//! Inference for NVIDIA's [Nemotron-Labs-Unified-ASR-0.6b] speech recognition model in candle.
//!
//! The model is a `FastConformer` encoder with a language-ID prompt and an RNN-T decoder.
//! [`convert::convert_nemo`] turns NVIDIA's `.nemo` checkpoint into a model directory once,
//! and [`Model`] loads it and transcribes 16 kHz mono audio, whole or as a [`Stream`].
//!
//! [Nemotron-Labs-Unified-ASR-0.6b]: https://huggingface.co/nvidia/nemotron-labs-unified-asr-0.6b

pub mod audio;
pub mod config;
pub mod convert;
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod decoder;
pub mod encoder;
pub mod error;
pub mod features;
pub mod model;
pub mod nn;
pub mod stream;

pub use config::ModelConfig;
pub use error::{Error, Result};
pub use model::{Model, Segment, TimedToken, Trace, Transcript};
pub use stream::{Stream, StreamConfig};
