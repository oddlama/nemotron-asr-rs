//! OpenAI-compatible and Wyoming speech-to-text server for NVIDIA's Nemotron-Labs-Unified-ASR.
//!
//! The binary (`main.rs`) wires these together; they're a library so the protocol and
//! formatting can be tested on their own.

pub mod engine;
pub mod languages;
pub mod openai;
pub mod realtime;
pub mod wyoming;
