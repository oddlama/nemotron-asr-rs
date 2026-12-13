//! Runs transcriptions on the model, one at a time, off the async runtime.

use std::sync::Arc;

use anyhow::{Context, Result};
use nemotron_asr::{Model, Transcript};
use tokio::sync::Semaphore;

/// The loaded model and the right to use it: transcriptions run one after the other in a
/// blocking thread, since each one fills the GPU on its own.
#[derive(Clone)]
pub struct Engine {
    model: Arc<Model>,
    turn: Arc<Semaphore>,
    /// The language used when a request doesn't name one.
    pub default_language: String,
    /// The model id clients see (`/v1/models`, Wyoming's `info`).
    pub model_id: String,
}

impl Engine {
    /// Wraps a loaded model.
    #[must_use]
    pub fn new(model: Model, default_language: String, model_id: String) -> Self {
        Self {
            model: Arc::new(model),
            turn: Arc::new(Semaphore::new(1)),
            default_language,
            model_id,
        }
    }

    /// The model's sample rate.
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.model.config().sample_rate
    }

    /// Whether the model has a prompt for `language`.
    #[must_use]
    pub fn knows_language(&self, language: &str) -> bool {
        self.model.config().prompt_index(language).is_ok()
    }

    /// Transcribes mono samples at [`Engine::sample_rate`], waiting for its turn.
    ///
    /// # Errors
    /// If the language is unknown, the audio unusable, or inference fails.
    pub async fn transcribe(&self, samples: Vec<f32>, language: String) -> Result<Transcript> {
        let _turn = self.turn.acquire().await.context("the engine shut down")?;
        let model = Arc::clone(&self.model);
        let started = std::time::Instant::now();
        #[allow(clippy::cast_precision_loss)]
        let seconds = samples.len() as f32 / self.sample_rate() as f32;
        let transcript = tokio::task::spawn_blocking(move || model.transcribe(&samples, &language))
            .await
            .context("the transcription thread failed")??;
        tracing::debug!(audio_seconds = seconds, elapsed = ?started.elapsed(), "transcribed");
        Ok(transcript)
    }
}
