//! Runs the model off the async runtime, one computation at a time: offline transcriptions
//! segment by segment and streams chunk by chunk take turns on the device, first come first
//! served, so a long upload doesn't stall live streams for more than one segment.

use std::sync::Arc;

use anyhow::{Context, Result, bail};
use nemotron_asr::{Model, Stream, StreamConfig, TimedToken, Transcript};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// Where the final transcript of streamed audio comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum FinalPass {
    /// Transcribe the whole utterance again with full context: more accurate than any
    /// streaming latency (the model card's German WER: 4.3 % against 5.5 % at 1.12 s), for
    /// one more pass over it.
    Offline,
    /// Keep what streaming decoded: the final text is the partial text.
    Streaming,
}

/// How the engine serves requests.
#[derive(Debug, Clone)]
pub struct Settings {
    /// The language used when a request doesn't name one.
    pub default_language: String,
    /// The model id clients see (`/v1/models`, Wyoming's `info`).
    pub model_id: String,
    /// The streaming context unless a client asks for another latency.
    pub stream: StreamConfig,
    /// Most streams at once.
    pub max_streams: usize,
    /// Where final transcripts of streams come from.
    pub final_pass: FinalPass,
}

/// The loaded model and the right to use it.
#[derive(Clone)]
pub struct Engine {
    model: Arc<Model>,
    turn: Arc<Semaphore>,
    streams: Arc<Semaphore>,
    settings: Arc<Settings>,
}

impl Engine {
    /// Wraps a loaded model.
    #[must_use]
    pub fn new(model: Model, settings: Settings) -> Self {
        Self {
            model: Arc::new(model),
            turn: Arc::new(Semaphore::new(1)),
            streams: Arc::new(Semaphore::new(settings.max_streams)),
            settings: Arc::new(settings),
        }
    }

    /// How the engine serves requests.
    #[must_use]
    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    /// The model's sample rate.
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.model.config().sample_rate
    }

    /// Seconds of `samples`.
    #[must_use]
    pub fn duration(&self, samples: &[f32]) -> f32 {
        self.model.duration(samples)
    }

    /// Whether the model has a prompt for `language`.
    #[must_use]
    pub fn knows_language(&self, language: &str) -> bool {
        self.model.config().prompt_index(language).is_ok()
    }

    /// Transcribes mono samples at [`Engine::sample_rate`], a turn per segment.
    ///
    /// # Errors
    /// If the language is unknown, the audio unusable, or inference fails.
    pub async fn transcribe(&self, samples: Vec<f32>, language: String) -> Result<Transcript> {
        let mut tokens = Vec::new();
        let samples = self
            .transcribe_segments(samples, language, |segment| tokens.extend(segment))
            .await?;
        Ok(self.model.assemble(tokens, self.model.duration(&samples)))
    }

    /// Like [`Engine::transcribe`], handing over each segment's tokens as soon as it's done;
    /// returns the samples.
    ///
    /// # Errors
    /// Like [`Engine::transcribe`].
    pub async fn transcribe_segments(
        &self,
        samples: Vec<f32>,
        language: String,
        mut segment_done: impl FnMut(Vec<TimedToken>),
    ) -> Result<Arc<Vec<f32>>> {
        if !self.knows_language(&language) {
            bail!("unknown language {language:?}");
        }
        let started = std::time::Instant::now();
        let samples = Arc::new(samples);
        let language = Arc::new(language);
        for range in self.model.segments(&samples) {
            let _turn = self.turn.acquire().await.context("the engine shut down")?;
            let (model, samples, language) = (
                Arc::clone(&self.model),
                Arc::clone(&samples),
                Arc::clone(&language),
            );
            let tokens = tokio::task::spawn_blocking(move || {
                model.transcribe_segment(&samples, range, &language)
            })
            .await
            .context("the transcription thread failed")??;
            segment_done(tokens);
        }
        tracing::debug!(
            audio_seconds = self.model.duration(&samples),
            elapsed = ?started.elapsed(),
            "transcribed"
        );
        Ok(samples)
    }

    /// Opens a stream, if fewer than the most streams are open.
    ///
    /// # Errors
    /// If too many streams are open, or the language is unknown.
    pub fn open_stream(&self, config: StreamConfig, language: &str) -> Result<LiveStream> {
        let permit = Arc::clone(&self.streams).try_acquire_owned().map_err(|_| {
            anyhow::anyhow!(
                "all {} streams are taken; try again later",
                self.settings.max_streams
            )
        })?;
        let stream = self.model.stream(config, language)?;
        tracing::debug!(%config, language, "opened a stream");
        Ok(LiveStream {
            engine: self.clone(),
            stream: Some(stream),
            _permit: permit,
        })
    }
}

/// An open stream on the engine: push audio, [`LiveStream::advance`] after each piece.
pub struct LiveStream {
    engine: Engine,
    /// `None` only while a step runs, or after one failed.
    stream: Option<Stream>,
    _permit: OwnedSemaphorePermit,
}

impl LiveStream {
    /// The stream, unless a step failed.
    #[must_use]
    pub fn stream(&self) -> Option<&Stream> {
        self.stream.as_ref()
    }

    /// Appends samples (mono, at the model's sample rate).
    pub fn push(&mut self, samples: &[f32]) {
        if let Some(stream) = self.stream.as_mut() {
            stream.push(samples);
        }
    }

    /// Decodes every chunk that's ready, a turn each; returns the new tokens.
    ///
    /// # Errors
    /// If inference fails; the stream is unusable afterwards.
    pub async fn advance(&mut self) -> Result<Vec<TimedToken>> {
        let mut tokens = Vec::new();
        while self.stream.as_ref().is_some_and(Stream::ready) {
            tokens.extend(self.run(false).await?);
        }
        Ok(tokens)
    }

    /// Decodes the rest; returns the new tokens.
    ///
    /// # Errors
    /// If inference fails.
    pub async fn finish(&mut self) -> Result<Vec<TimedToken>> {
        self.run(true).await
    }

    async fn run(&mut self, finish: bool) -> Result<Vec<TimedToken>> {
        let _turn = self
            .engine
            .turn
            .acquire()
            .await
            .context("the engine shut down")?;
        let mut stream = self.stream.take().context("the stream failed before")?;
        let model = Arc::clone(&self.engine.model);
        let started = std::time::Instant::now();
        let (stream, tokens) = tokio::task::spawn_blocking(move || {
            let tokens = if finish {
                model.finish(&mut stream)
            } else {
                model.step(&mut stream)
            };
            (stream, tokens)
        })
        .await
        .context("the streaming thread failed")?;
        tracing::trace!(
            elapsed = ?started.elapsed(),
            decoded = stream.decoded_seconds(),
            backlog = stream.pending_seconds(),
            "stream step"
        );
        let tokens = tokens?;
        self.stream = Some(stream);
        Ok(tokens)
    }
}
