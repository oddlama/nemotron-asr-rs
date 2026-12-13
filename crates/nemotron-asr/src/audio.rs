//! Audio into the model's input: mono `f32` samples at its sample rate.
//!
//! [`decode`] reads what clients upload: WAV, FLAC, MP3, AAC and ALAC (also in MP4/M4A),
//! Vorbis, and Opus (through libopus), in RIFF, MP4, Ogg, Matroska/WebM, CAF or AIFF.
//! [`pcm_s16le`] takes the raw PCM that Wyoming clients stream.

use std::io::Cursor;
use std::sync::OnceLock;

use rubato::audioadapter_buffers::owned::InterleavedOwned;
use rubato::{Fft, FixedSync, Resampler};
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::codecs::registry::CodecRegistry;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::{MediaSourceStream, MediaSourceStreamOptions};
use symphonia::core::meta::MetadataOptions;

use crate::error::{Error, Result};

/// Symphonia's codecs and libopus.
fn codecs() -> &'static CodecRegistry {
    static CODECS: OnceLock<CodecRegistry> = OnceLock::new();
    CODECS.get_or_init(|| {
        let mut registry = CodecRegistry::new();
        symphonia::default::register_enabled_codecs(&mut registry);
        registry.register_audio_decoder::<symphonia_adapter_libopus::OpusDecoder>();
        registry
    })
}

/// Decodes an audio file into mono samples at `sample_rate`.
///
/// `extension` (`"mp3"`, `"webm"`, ...) helps guessing the container; the content decides.
/// Several channels are averaged. Corrupt packets are skipped, as players do.
///
/// # Errors
/// If the container or codec isn't supported, or nothing decodes.
pub fn decode(bytes: Vec<u8>, extension: Option<&str>, sample_rate: u32) -> Result<Vec<f32>> {
    let audio_error = |e: SymphoniaError| Error::Audio(e.to_string());
    let source = MediaSourceStream::new(
        Box::new(Cursor::new(bytes)),
        MediaSourceStreamOptions::default(),
    );
    let mut hint = Hint::new();
    if let Some(extension) = extension {
        hint.with_extension(extension);
    }
    let mut format = symphonia::default::get_probe()
        .probe(
            &hint,
            source,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(audio_error)?;
    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| Error::Audio("no audio track".into()))?;
    let track_id = track.id;
    let params = track
        .codec_params
        .as_ref()
        .and_then(|p| p.audio())
        .cloned()
        .ok_or_else(|| Error::Audio("the audio track has no codec parameters".into()))?;
    let mut decoder = codecs()
        .make_audio_decoder(&params, &AudioDecoderOptions::default())
        .map_err(audio_error)?;
    let (mut interleaved, mut scratch) = (Vec::new(), Vec::new());
    let (mut channels, mut rate) = (0, 0);
    loop {
        let packet = match format.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) => break,
            Err(SymphoniaError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(e) => return Err(audio_error(e)),
        };
        if packet.track_id != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(buffer) => {
                let spec = buffer.spec();
                let (c, r) = (spec.channels().count(), spec.rate());
                if channels != 0 && (c, r) != (channels, rate) {
                    return Err(Error::Audio(
                        "the channels or sample rate change mid-stream".into(),
                    ));
                }
                (channels, rate) = (c, r);
                buffer.copy_to_vec_interleaved::<f32>(&mut scratch);
                interleaved.extend_from_slice(&scratch);
            }
            Err(SymphoniaError::DecodeError(e)) => {
                tracing::debug!(error = e, "skipping a corrupt packet");
            }
            Err(e) => return Err(audio_error(e)),
        }
    }
    if channels == 0 || interleaved.is_empty() {
        return Err(Error::Audio("no audio decoded".into()));
    }
    resample(&mono(&interleaved, channels), rate, sample_rate)
}

/// Converts raw little-endian 16-bit PCM into mono samples at `sample_rate`.
///
/// # Errors
/// If `channels` or `rate` is zero.
pub fn pcm_s16le(bytes: &[u8], channels: usize, rate: u32, sample_rate: u32) -> Result<Vec<f32>> {
    if channels == 0 || rate == 0 {
        return Err(Error::Audio(format!("{channels} channels at {rate} Hz")));
    }
    let samples: Vec<f32> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&pair| f32::from(i16::from_le_bytes(pair)) / 32768.0)
        .collect();
    resample(&mono(&samples, channels), rate, sample_rate)
}

/// Averages interleaved channels.
fn mono(interleaved: &[f32], channels: usize) -> Vec<f32> {
    if channels == 1 {
        return interleaved.to_vec();
    }
    #[allow(clippy::cast_precision_loss)]
    let n = channels as f32;
    interleaved
        .chunks_exact(channels)
        .map(|f| f.iter().sum::<f32>() / n)
        .collect()
}

/// Resamples mono audio with an FFT resampler; returns it as is if the rates match.
///
/// # Errors
/// If the resampler can't be built for these rates.
pub fn resample(samples: &[f32], from: u32, to: u32) -> Result<Vec<f32>> {
    if from == to || samples.is_empty() {
        return Ok(samples.to_vec());
    }
    let resample_error =
        |e: &dyn std::fmt::Display| Error::Audio(format!("resampling {from} Hz to {to} Hz: {e}"));
    let mut resampler = Fft::<f32>::new(from as usize, to as usize, 1024, 1, FixedSync::Both)
        .map_err(|e| resample_error(&e))?;
    let input = InterleavedOwned::new_from(samples.to_vec(), 1, samples.len())
        .map_err(|e| resample_error(&e))?;
    let output = resampler
        .process_all(&input, samples.len(), None)
        .map_err(|e| resample_error(&e))?;
    Ok(output.take_data())
}
