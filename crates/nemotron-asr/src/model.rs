//! The whole model: frontend, encoder, language prompt and decoder.

use std::ops::Range;
use std::path::Path;

use candle_core::{DType, Device, Tensor};

use crate::config::ModelConfig;
use crate::convert::{CONFIG_FILE, WEIGHTS_FILE};
use crate::decoder::{Decoder, Prompt};
use crate::encoder::{Encoder, EncoderTrace};
use crate::error::Result;
use crate::features::{Features, Frontend};
use crate::nn::Weights;

/// Longest audio encoded in one pass, in seconds, unless set with
/// [`Model::set_max_segment_seconds`]. The encoder attends over a whole pass, so its memory
/// grows with the square of the length; longer audio is split at quiet points.
pub const DEFAULT_MAX_SEGMENT_SECONDS: f32 = 60.0;

/// A transcription.
#[derive(Debug, Clone, PartialEq)]
pub struct Transcript {
    /// The text, with punctuation and capitalization.
    pub text: String,
    /// The tokens it was decoded from, in order.
    pub tokens: Vec<TimedToken>,
    /// Length of the audio, in seconds.
    pub duration: f32,
}

/// A decoded token and when the decoder emitted it.
#[derive(Debug, Clone, PartialEq)]
pub struct TimedToken {
    /// The token id.
    pub id: u32,
    /// Its text: a `SentencePiece` piece, with a leading space where a word starts.
    pub text: String,
    /// Start of the encoder frame it was emitted at, in seconds from the start of the audio.
    pub time: f32,
}

/// A stretch of the transcript, for subtitles or `verbose_json`.
#[derive(Debug, Clone, PartialEq)]
pub struct Segment {
    /// Start, in seconds.
    pub start: f32,
    /// End, in seconds.
    pub end: f32,
    /// The text.
    pub text: String,
}

impl Transcript {
    /// Splits the transcript into segments at sentence ends, and at word starts once a
    /// segment is `max_seconds` long. A segment ends where the next one starts, the last one
    /// at the end of the audio.
    #[must_use]
    pub fn segments(&self, max_seconds: f32) -> Vec<Segment> {
        let mut segments: Vec<Segment> = Vec::new();
        let mut current: Option<Segment> = None;
        for token in &self.tokens {
            let starts_word = token.text.starts_with(' ');
            let too_long = current
                .as_ref()
                .is_some_and(|s| token.time - s.start >= max_seconds);
            if starts_word
                && too_long
                && let Some(mut s) = current.take()
            {
                s.end = token.time;
                segments.push(s);
            }
            let segment = current.get_or_insert_with(|| Segment {
                start: token.time,
                end: token.time,
                text: String::new(),
            });
            segment.text.push_str(&token.text);
            if token.text.ends_with(['.', '?', '!'])
                && let Some(s) = current.take()
            {
                segments.push(s);
            }
        }
        segments.extend(current);
        let mut ends: Vec<f32> = segments.iter().skip(1).map(|s| s.start).collect();
        ends.push(self.duration);
        for (segment, end) in segments.iter_mut().zip(ends) {
            segment.end = end.max(segment.start);
            segment.text = segment.text.trim().to_owned();
        }
        segments
    }
}

/// Every intermediate result of a single-pass transcription, to compare against `NeMo`.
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
    pub(crate) config: ModelConfig,
    pub(crate) frontend: Frontend,
    pub(crate) encoder: Encoder,
    pub(crate) prompt: Prompt,
    pub(crate) decoder: Decoder,
    device: Device,
    max_segment_seconds: f32,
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
            max_segment_seconds: DEFAULT_MAX_SEGMENT_SECONDS,
        })
    }

    /// Runs the largest computations once: the longest segment [`Model::segments`] makes
    /// (the maximum, plus a remainder under half a second it absorbs) and a full window of
    /// each streaming context. The device then holds the memory they need (see
    /// [`cuda::retain_memory`](crate::cuda)) and has loaded every kernel, so the first
    /// request is as fast as any.
    ///
    /// # Errors
    /// On a device error, such as running out of memory.
    pub fn warm_up(&self, streams: &[crate::StreamConfig]) -> Result<()> {
        let rate = self.config.sample_rate;
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss
        )]
        let longest = ((self.max_segment_seconds + 0.5) * rate as f32) as usize;
        let silence = vec![0.0; longest];
        self.transcribe_segment(&silence, 0..longest, "auto")?;
        let frame_samples =
            self.config.frontend.hop_length * self.config.encoder.subsampling_factor;
        for &config in streams {
            let window = (config.left + config.chunk + config.right) * frame_samples;
            self.transcribe_streaming(silence.get(..window).unwrap_or_default(), config, "auto")?;
        }
        Ok(())
    }

    /// The model's configuration.
    #[must_use]
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Sets the longest audio encoded in one pass (see [`DEFAULT_MAX_SEGMENT_SECONDS`]).
    pub fn set_max_segment_seconds(&mut self, seconds: f32) {
        self.max_segment_seconds = seconds.max(1.0);
    }

    /// Seconds of audio per encoder frame.
    fn seconds_per_frame(&self) -> f32 {
        let samples = self.config.frontend.hop_length * self.config.encoder.subsampling_factor;
        #[allow(clippy::cast_precision_loss)]
        let seconds = samples as f32 / self.config.sample_rate as f32;
        seconds
    }

    /// Transcribes `samples` (mono, at [`ModelConfig::sample_rate`], in [-1, 1]) spoken in
    /// `language` (`de`, `en-US`, ... or `auto`). Audio longer than the maximum segment is
    /// split at quiet points and transcribed piece by piece.
    ///
    /// # Errors
    /// If the language is unknown, the audio too short, or a device error occurs.
    pub fn transcribe(&self, samples: &[f32], language: &str) -> Result<Transcript> {
        let mut tokens = Vec::new();
        for range in self.segments(samples) {
            tokens.extend(self.transcribe_segment(samples, range, language)?);
        }
        Ok(self.assemble(tokens, self.duration(samples)))
    }

    /// The pieces [`Model::transcribe`] encodes one at a time: all of `samples`, or pieces of
    /// at most [`Model::set_max_segment_seconds`] cut at quiet points.
    #[must_use]
    pub fn segments(&self, samples: &[f32]) -> Vec<Range<usize>> {
        split_at_quiet_points(samples, self.config.sample_rate, self.max_segment_seconds)
    }

    /// Transcribes `range` of `samples` (one of [`Model::segments`]) in one pass; the
    /// tokens' times count from the start of `samples`.
    ///
    /// # Errors
    /// Like [`Model::transcribe`].
    pub fn transcribe_segment(
        &self,
        samples: &[f32],
        range: Range<usize>,
        language: &str,
    ) -> Result<Vec<TimedToken>> {
        let prompt = self.config.prompt_index(language)?;
        #[allow(clippy::cast_precision_loss)]
        let offset = range.start as f32 / self.config.sample_rate as f32;
        let segment = samples.get(range).unwrap_or_default();
        let features = self.frontend.compute(segment)?;
        let encoded = self
            .encoder
            .forward(&self.features_tensor(&features)?, features.valid)?;
        let prompted = self.prompt.forward(&encoded, prompt)?;
        Ok(self.timed(&self.decoder.greedy(&prompted)?, offset))
    }

    /// Seconds of `samples`.
    #[must_use]
    pub fn duration(&self, samples: &[f32]) -> f32 {
        #[allow(clippy::cast_precision_loss)]
        let seconds = samples.len() as f32 / self.config.sample_rate as f32;
        seconds
    }

    /// Transcribes `samples` in a single pass, keeping every intermediate result.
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
        let tokens = self.timed(&self.decoder.greedy(&prompted)?, 0.0);
        #[allow(clippy::cast_precision_loss)]
        let duration = samples.len() as f32 / self.config.sample_rate as f32;
        Ok(Trace {
            features,
            encoder: encoder_trace,
            prompted,
            transcript: self.assemble(tokens, duration),
        })
    }

    pub(crate) fn timed(&self, decoded: &[(u32, usize)], offset: f32) -> Vec<TimedToken> {
        let per_frame = self.seconds_per_frame();
        decoded
            .iter()
            .map(|&(id, frame)| {
                #[allow(clippy::cast_precision_loss)]
                let time = offset + frame as f32 * per_frame;
                TimedToken {
                    id,
                    text: self.decoder.piece(id),
                    time,
                }
            })
            .collect()
    }

    /// Joins tokens into the transcript of `duration` seconds of audio.
    #[must_use]
    pub fn assemble(&self, tokens: Vec<TimedToken>, duration: f32) -> Transcript {
        let ids: Vec<u32> = tokens.iter().map(|t| t.id).collect();
        Transcript {
            text: self.decoder.detokenize(&ids),
            tokens,
            duration,
        }
    }

    pub(crate) fn features_tensor(&self, features: &Features) -> Result<Tensor> {
        Ok(Tensor::from_slice(
            &features.data,
            (1, features.n_mels, features.frames),
            &self.device,
        )?)
    }
}

/// Splits audio longer than `max_seconds` at quiet points: each cut falls in the quietest
/// 300 ms of the second half of the allowed span, so a cut rarely lands inside a word.
/// A remainder shorter than half a second joins the segment before it.
#[must_use]
pub fn split_at_quiet_points(
    samples: &[f32],
    sample_rate: u32,
    max_seconds: f32,
) -> Vec<Range<usize>> {
    let rate = sample_rate as usize;
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    let max = (max_seconds * sample_rate as f32) as usize;
    if samples.len() <= max {
        // One segment: all of it.
        #[allow(clippy::single_range_in_vec_init)]
        return vec![0..samples.len()];
    }
    // Mean square per 10 ms, then smoothed over 300 ms.
    let hop = (rate / 100).max(1);
    let energy: Vec<f32> = samples
        .chunks(hop)
        .map(|c| {
            #[allow(clippy::cast_precision_loss)]
            let n = c.len() as f32;
            c.iter().map(|x| x * x).sum::<f32>() / n
        })
        .collect();
    let window = 30;
    let mut smoothed = vec![0.0f32; energy.len()];
    let mut sum = 0.0f32;
    for (i, &e) in energy.iter().enumerate() {
        sum += e;
        if i >= window {
            sum -= energy.get(i - window).copied().unwrap_or(0.0);
        }
        if let Some(s) = smoothed.get_mut(i) {
            *s = sum;
        }
    }
    let mut ranges = Vec::new();
    let mut start = 0;
    while samples.len() - start > max {
        let (lo, hi) = ((start + max / 2) / hop, (start + max) / hop);
        let quietest = (lo..hi.min(smoothed.len()))
            .min_by(|&a, &b| {
                smoothed
                    .get(a)
                    .partial_cmp(&smoothed.get(b))
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(hi);
        // The smoothed value at i covers the 300 ms before it: cut in its middle.
        let cut = (quietest.saturating_sub(window / 2) * hop).clamp(start + hop, start + max);
        ranges.push(start..cut);
        start = cut;
    }
    if samples.len() - start < rate / 2
        && let Some(last) = ranges.last_mut()
    {
        last.end = samples.len();
        return ranges;
    }
    ranges.push(start..samples.len());
    ranges
}
