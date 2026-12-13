//! Streaming transcription: `NeMo`'s buffered streaming of the unified model, the way
//! `speech_to_text_streaming_infer_rnnt.py` runs it, fed incrementally.
//!
//! Each step encodes a window of `left + chunk + right` encoder frames of audio with chunked
//! attention and decodes only the `chunk` frames; the right context is the look-ahead, so a
//! token is final `chunk + right` after it was spoken (the algorithmic latency). The left
//! context is re-encoded every step, the decoder's state carries over.

use std::fmt;
use std::str::FromStr;

use candle_core::Tensor;

use crate::decoder::DecoderState;
use crate::error::{Error, Result};
use crate::model::{Model, TimedToken, Transcript};

/// Seconds of audio per encoder frame of this model (8 x 10 ms feature frames).
pub const FRAME_SECONDS: f32 = 0.08;

/// The attention context of streaming, in encoder frames of [`FRAME_SECONDS`]: each step
/// decodes `chunk` frames, sees `left` frames before them and waits for `right` frames of
/// look-ahead after them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StreamConfig {
    /// Frames of history each chunk sees; the model was trained with 70 (5.6 s).
    pub left: usize,
    /// Frames decoded per step, at least one.
    pub chunk: usize,
    /// Frames of look-ahead, at least one.
    pub right: usize,
}

impl StreamConfig {
    /// 0.16 s latency (chunk 0.08 s, right 0.08 s), the lowest the model supports.
    pub const MINIMAL: Self = Self::new(70, 1, 1);
    /// 0.56 s latency (chunk 0.16 s, right 0.40 s).
    pub const LOW: Self = Self::new(70, 2, 5);
    /// 1.12 s latency (chunk 0.56 s, right 0.56 s).
    pub const MEDIUM: Self = Self::new(70, 7, 7);
    /// 2.08 s latency (chunk 1.04 s, right 1.04 s), the most accurate.
    pub const HIGH: Self = Self::new(70, 13, 13);

    const fn new(left: usize, chunk: usize, right: usize) -> Self {
        Self { left, chunk, right }
    }

    /// The presets with their names, from the lowest latency.
    pub const PRESETS: [(&'static str, Self); 4] = [
        ("minimal", Self::MINIMAL),
        ("low", Self::LOW),
        ("medium", Self::MEDIUM),
        ("high", Self::HIGH),
    ];

    /// A context from seconds, each a multiple of [`FRAME_SECONDS`].
    ///
    /// # Errors
    /// If a value isn't a multiple of 80 ms, or `chunk` or `right` is zero.
    pub fn from_seconds(left: f32, chunk: f32, right: f32) -> Result<Self> {
        let frames = |name: &str, seconds: f32| -> Result<usize> {
            let frames = seconds / FRAME_SECONDS;
            if !frames.is_finite() || frames < 0.0 || (frames - frames.round()).abs() > 1e-3 {
                return Err(Error::Config(format!(
                    "streaming {name} of {seconds} s is not a multiple of {FRAME_SECONDS} s"
                )));
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let frames = frames.round() as usize;
            Ok(frames)
        };
        Self::new(
            frames("left context", left)?,
            frames("chunk", chunk)?,
            frames("right context", right)?,
        )
        .validated()
    }

    /// Checks that `chunk` and `right` are at least one frame.
    ///
    /// # Errors
    /// If they aren't: `NeMo`'s buffering needs both.
    pub fn validated(self) -> Result<Self> {
        if self.chunk == 0 || self.right == 0 {
            return Err(Error::Config(format!(
                "streaming needs a chunk and right context of at least one frame, not {self}"
            )));
        }
        Ok(self)
    }

    /// The algorithmic latency, `chunk + right`, in seconds.
    #[must_use]
    pub fn latency_seconds(&self) -> f32 {
        #[allow(clippy::cast_precision_loss)]
        let frames = (self.chunk + self.right) as f32;
        frames * FRAME_SECONDS
    }
}

impl Default for StreamConfig {
    fn default() -> Self {
        Self::LOW
    }
}

impl fmt::Display for StreamConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        #[allow(clippy::cast_precision_loss)]
        let seconds = |frames: usize| frames as f32 * FRAME_SECONDS;
        write!(
            f,
            "{},{},{}",
            seconds(self.left),
            seconds(self.chunk),
            seconds(self.right)
        )
    }
}

/// A preset name (`minimal`, `low`, `medium`, `high`) or `LEFT,CHUNK,RIGHT` in seconds.
impl FromStr for StreamConfig {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        if let Some((_, preset)) = Self::PRESETS.iter().find(|(name, _)| *name == s) {
            return Ok(*preset);
        }
        let parts: Vec<f32> = s
            .split(',')
            .map(|p| p.trim().parse::<f32>())
            .collect::<Result<_, _>>()
            .map_err(|e| Error::Config(format!("streaming context {s:?}: {e}")))?;
        match parts.as_slice() {
            &[left, chunk, right] => Self::from_seconds(left, chunk, right),
            _ => Err(Error::Config(format!(
                "streaming context {s:?}: expected a preset or LEFT,CHUNK,RIGHT in seconds"
            ))),
        }
    }
}

/// `NeMo`'s `ContextSize`: how the window's samples divide into left context, chunk and right
/// context.
#[derive(Debug, Clone, Copy, Default)]
struct Context {
    left: usize,
    chunk: usize,
    right: usize,
}

impl Context {
    fn total(self) -> usize {
        self.left + self.chunk + self.right
    }

    /// `ContextSize.add_frames_get_removed_`: `added` samples arrive on the right; returns how
    /// many old ones to drop on the left to keep the window at the expected size.
    fn add(&mut self, added: usize, last: bool, expected: Self) -> usize {
        self.left += self.chunk;
        self.chunk = 0;
        self.right += added;
        if last {
            self.chunk = self.right;
            self.right = 0;
        } else if self.right > expected.chunk {
            self.chunk = expected.chunk;
            self.right -= expected.chunk;
        }
        let extra = self.total().saturating_sub(expected.total());
        self.left = self.left.saturating_sub(extra);
        extra
    }
}

/// One stream of audio being transcribed as it arrives: [`Stream::push`] samples, run
/// [`Model::step`] while it is [`Stream::ready`], and [`Model::finish`] at the end. Tokens
/// are final once decoded; the transcript only grows.
///
/// The result is exactly that of `NeMo`'s streaming over the whole audio, however it was
/// pushed: a stream that ends right after a full step decodes the look-ahead that step
/// already encoded, which is what `NeMo` gets from the same window.
pub struct Stream {
    config: StreamConfig,
    prompt: usize,
    frame_samples: usize,
    sample_rate: u32,
    expected: Context,
    context: Context,
    window: Vec<f32>,
    pending: Vec<f32>,
    started: bool,
    finished: bool,
    state: Option<DecoderState>,
    /// The encoder output after the last step's chunk, if the stream ends there.
    tail: Option<Tensor>,
    decoded_frames: usize,
    received: usize,
    tokens: Vec<TimedToken>,
}

impl Stream {
    /// Appends samples (mono, at the model's sample rate, in [-1, 1]). Ignored once finished.
    pub fn push(&mut self, samples: &[f32]) {
        if !self.finished {
            self.pending.extend_from_slice(samples);
            self.received += samples.len();
        }
    }

    /// Samples the next step adds to the window.
    fn needed(&self) -> usize {
        let chunk = self.expected.chunk;
        if self.started {
            chunk
        } else {
            chunk + self.expected.right
        }
    }

    /// Whether enough audio arrived for [`Model::step`] to decode another chunk.
    #[must_use]
    pub fn ready(&self) -> bool {
        !self.finished && self.pending.len() >= self.needed()
    }

    /// Whether [`Model::finish`] ran.
    #[must_use]
    pub fn finished(&self) -> bool {
        self.finished
    }

    /// The context this stream runs with.
    #[must_use]
    pub fn config(&self) -> StreamConfig {
        self.config
    }

    /// The tokens decoded so far.
    #[must_use]
    pub fn tokens(&self) -> &[TimedToken] {
        &self.tokens
    }

    /// The text decoded so far.
    #[must_use]
    pub fn text(&self) -> String {
        let text: String = self.tokens.iter().map(|t| t.text.as_str()).collect();
        text.trim_start().to_owned()
    }

    /// Seconds of audio pushed.
    #[must_use]
    pub fn received_seconds(&self) -> f32 {
        #[allow(clippy::cast_precision_loss)]
        let seconds = self.received as f32 / self.sample_rate as f32;
        seconds
    }

    /// Seconds of audio decoded: no token will be earlier than this.
    #[must_use]
    pub fn decoded_seconds(&self) -> f32 {
        #[allow(clippy::cast_precision_loss)]
        let seconds = self.decoded_frames as f32 * FRAME_SECONDS;
        seconds
    }

    /// Seconds of pushed audio still waiting for a step.
    #[must_use]
    pub fn pending_seconds(&self) -> f32 {
        #[allow(clippy::cast_precision_loss)]
        let seconds = self.pending.len() as f32 / self.sample_rate as f32;
        seconds
    }

    /// Everything decoded so far as a transcript of the audio pushed.
    #[must_use]
    pub fn transcript(&self) -> Transcript {
        Transcript {
            text: self.text(),
            tokens: self.tokens.clone(),
            duration: self.received_seconds(),
        }
    }
}

impl Model {
    /// Starts streaming transcription of audio spoken in `language` (`de`, ... or `auto`;
    /// the model card recommends naming it for low latencies).
    ///
    /// # Errors
    /// If the language is unknown or the context invalid.
    pub fn stream(&self, config: StreamConfig, language: &str) -> Result<Stream> {
        let config = config.validated()?;
        let prompt = self.config.prompt_index(language)?;
        let frame_samples =
            self.config.frontend.hop_length * self.config.encoder.subsampling_factor;
        #[allow(clippy::cast_precision_loss)]
        let frame_seconds = frame_samples as f32 / self.config.sample_rate as f32;
        if (frame_seconds - FRAME_SECONDS).abs() > 1e-6 {
            return Err(Error::Config(format!(
                "encoder frames of {frame_seconds} s, streaming expects {FRAME_SECONDS} s"
            )));
        }
        let expected = Context {
            left: config.left * frame_samples,
            chunk: config.chunk * frame_samples,
            right: config.right * frame_samples,
        };
        Ok(Stream {
            config,
            prompt,
            frame_samples,
            sample_rate: self.config.sample_rate,
            expected,
            context: Context::default(),
            window: Vec::with_capacity(expected.total()),
            pending: Vec::new(),
            started: false,
            finished: false,
            state: None,
            tail: None,
            decoded_frames: 0,
            received: 0,
            tokens: Vec::new(),
        })
    }

    /// Decodes the next chunk if the stream is [`Stream::ready`]; returns the new tokens.
    ///
    /// # Errors
    /// On a device error.
    pub fn step(&self, stream: &mut Stream) -> Result<Vec<TimedToken>> {
        if !stream.ready() {
            return Ok(Vec::new());
        }
        self.advance(stream, false)
    }

    /// Decodes everything left, the last chunk without look-ahead; returns the new tokens.
    /// The stream takes no more audio afterwards.
    ///
    /// # Errors
    /// On a device error.
    pub fn finish(&self, stream: &mut Stream) -> Result<Vec<TimedToken>> {
        if stream.finished {
            return Ok(Vec::new());
        }
        let mut tokens = Vec::new();
        while stream.pending.len() > stream.needed() {
            tokens.extend(self.advance(stream, false)?);
        }
        if !stream.pending.is_empty() {
            tokens.extend(self.advance(stream, true)?);
        } else if let Some(tail) = stream.tail.take() {
            tokens.extend(self.decode(stream, &tail)?);
        }
        stream.finished = true;
        Ok(tokens)
    }

    /// One step of `NeMo`'s loop: adds the next samples to the window, encodes it, decodes
    /// the chunk (on the last step, everything after the left context).
    fn advance(&self, stream: &mut Stream, last: bool) -> Result<Vec<TimedToken>> {
        stream.tail = None;
        let take = stream.needed().min(stream.pending.len());
        stream.window.extend(stream.pending.drain(..take));
        let extra = stream.context.add(take, last, stream.expected);
        stream.window.drain(..extra.min(stream.window.len()));
        stream.started = true;

        let features = self.frontend.compute(&stream.window)?;
        let encoded = self.encoder.forward_chunked(
            &self.features_tensor(&features)?,
            features.valid,
            stream.config,
        )?;
        let frames = encoded.dim(1)?;
        let left = (stream.context.left / stream.frame_samples).min(frames);
        let decode = if last {
            frames - left
        } else {
            (stream.context.chunk / stream.frame_samples).min(frames - left)
        };
        let chunk = encoded.narrow(1, left, decode)?;
        if !last {
            stream.tail = Some(encoded.narrow(1, left + decode, frames - left - decode)?);
        }
        self.decode(stream, &chunk)
    }

    /// Applies the prompt to encoder frames and decodes them after what came before.
    fn decode(&self, stream: &mut Stream, encoded: &Tensor) -> Result<Vec<TimedToken>> {
        let frames = encoded.dim(1)?;
        if frames == 0 {
            return Ok(Vec::new());
        }
        let state = match stream.state.as_mut() {
            Some(state) => state,
            None => stream.state.insert(self.decoder.start(encoded.device())?),
        };
        let prompted = self.prompt.forward(encoded, stream.prompt)?;
        let decoded = self.decoder.greedy_from(&prompted, state)?;
        #[allow(clippy::cast_precision_loss)]
        let offset = stream.decoded_frames as f32 * FRAME_SECONDS;
        let tokens = self.timed(&decoded, offset);
        stream.decoded_frames += frames;
        stream.tokens.extend_from_slice(&tokens);
        Ok(tokens)
    }

    /// Transcribes `samples` by streaming them in one go: what a live stream of the same
    /// audio would produce.
    ///
    /// # Errors
    /// Like [`Model::stream`] and [`Model::finish`].
    pub fn transcribe_streaming(
        &self,
        samples: &[f32],
        config: StreamConfig,
        language: &str,
    ) -> Result<Transcript> {
        let mut stream = self.stream(config, language)?;
        stream.push(samples);
        self.finish(&mut stream)?;
        Ok(stream.transcript())
    }
}
