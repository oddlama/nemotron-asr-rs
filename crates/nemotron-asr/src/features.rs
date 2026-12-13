//! Log-mel features, as `NeMo`'s `AudioToMelSpectrogramPreprocessor` computes them at
//! inference: preemphasis, a centered STFT, the power spectrum through the model's own mel
//! filterbank, a guarded log, and per-feature normalization over the valid frames.
//!
//! This runs on the CPU in `f32`, like `NeMo`, which keeps the STFT out of autocast.

use std::sync::Arc;

use realfft::{RealFftPlanner, RealToComplex};

use crate::config::FrontendConfig;
use crate::error::{Error, Result};

/// Turns 16 kHz mono samples into normalized log-mel features.
///
/// Holds the window, centered in the FFT size, and the filterbank from the checkpoint, so
/// both are bit for bit the ones `NeMo` used.
pub struct Frontend {
    config: FrontendConfig,
    /// `n_fft` long: the checkpoint's window, zero-padded on both sides like `torch.stft`.
    window: Vec<f32>,
    /// `n_mels` rows of `n_fft / 2 + 1` bins.
    filterbank: Vec<f32>,
    fft: Arc<dyn RealToComplex<f32>>,
}

/// Log-mel features of one utterance.
#[derive(Debug, Clone)]
pub struct Features {
    /// `n_mels` rows of `frames` values each (mel-major, like `NeMo`'s `[B, n_mels, T]`).
    pub data: Vec<f32>,
    /// Number of mel bins.
    pub n_mels: usize,
    /// Frames in `data`: one more than `valid`, because the STFT is centered.
    pub frames: usize,
    /// Frames that hold audio; the rest are zero and must be ignored.
    pub valid: usize,
}

impl Frontend {
    /// Builds the frontend from the window and filterbank stored with the weights.
    ///
    /// # Errors
    /// If their sizes don't match the config.
    pub fn new(config: FrontendConfig, window: &[f32], filterbank: Vec<f32>) -> Result<Self> {
        let bins = config.n_fft / 2 + 1;
        if window.len() != config.window_length || config.window_length > config.n_fft {
            return Err(Error::Config(format!(
                "window of {} samples for window_length {} and n_fft {}",
                window.len(),
                config.window_length,
                config.n_fft
            )));
        }
        if filterbank.len() != config.n_mels * bins {
            return Err(Error::Config(format!(
                "filterbank of {} values, expected {} mels x {bins} bins",
                filterbank.len(),
                config.n_mels
            )));
        }
        let mut centered = vec![0.0; config.n_fft];
        let offset = (config.n_fft - config.window_length) / 2;
        if let Some(slot) = centered.get_mut(offset..offset + window.len()) {
            slot.copy_from_slice(window);
        }
        let fft = RealFftPlanner::<f32>::new().plan_fft_forward(config.n_fft);
        Ok(Self {
            config,
            window: centered,
            filterbank,
            fft,
        })
    }

    /// The configuration this frontend was built with.
    #[must_use]
    pub fn config(&self) -> &FrontendConfig {
        &self.config
    }

    /// Computes the features of `samples` (mono, at the model's sample rate, in [-1, 1]).
    ///
    /// # Errors
    /// If the audio is shorter than two frames, which per-feature normalization needs.
    pub fn compute(&self, samples: &[f32]) -> Result<Features> {
        let c = &self.config;
        let valid = samples.len() / c.hop_length;
        if valid < 2 {
            return Err(Error::Audio(format!(
                "{} samples is too short: at least {} are needed",
                samples.len(),
                2 * c.hop_length
            )));
        }
        let half = c.n_fft / 2;
        let bins = half + 1;
        // Preemphasis, then the STFT's center padding with zeros on both sides.
        let mut padded = vec![0.0f32; samples.len() + c.n_fft];
        let mut previous = None;
        for (out, &x) in padded.iter_mut().skip(half).zip(samples) {
            *out = match previous {
                Some(p) => x - c.preemphasis * p,
                None => x,
            };
            previous = Some(x);
        }
        let frames = 1 + samples.len() / c.hop_length;
        let mut data = vec![0.0f32; c.n_mels * frames];
        let mut input = self.fft.make_input_vec();
        let mut spectrum = self.fft.make_output_vec();
        let mut power = vec![0.0f32; bins];
        for t in 0..frames {
            let start = t * c.hop_length;
            let segment = padded
                .get(start..start + c.n_fft)
                .ok_or_else(|| Error::Audio("frame out of range".into()))?;
            for ((dst, &x), &w) in input.iter_mut().zip(segment).zip(&self.window) {
                *dst = x * w;
            }
            self.fft
                .process(&mut input, &mut spectrum)
                .map_err(|e| Error::Audio(format!("FFT: {e}")))?;
            for (p, z) in power.iter_mut().zip(&spectrum) {
                // NeMo takes the magnitude and squares it again.
                let magnitude = (z.re * z.re + z.im * z.im).sqrt();
                *p = magnitude * magnitude;
            }
            for (m, row) in self.filterbank.chunks_exact(bins).enumerate() {
                let energy: f32 = row.iter().zip(&power).map(|(f, p)| f * p).sum();
                if let Some(slot) = data.get_mut(m * frames + t) {
                    *slot = (energy + c.log_guard).ln();
                }
            }
        }
        // Per-feature normalization over the valid frames; the rest becomes zero.
        #[allow(clippy::cast_precision_loss)]
        let (n, n_minus_one) = (valid as f32, (valid - 1) as f32);
        for row in data.chunks_exact_mut(frames) {
            let (head, tail) = row.split_at_mut(valid);
            let mean = head.iter().sum::<f32>() / n;
            let variance = head.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / n_minus_one;
            let std = variance.sqrt() + c.normalize_epsilon;
            for x in head {
                *x = (*x - mean) / std;
            }
            tail.fill(0.0);
        }
        Ok(Features {
            data,
            n_mels: c.n_mels,
            frames,
            valid,
        })
    }
}
