//! Compares streaming transcription against `NeMo`'s buffered streaming, from results that
//! `scripts/nemo-streaming-reference.py` recorded.
//!
//! Needs `NEMOTRON_ASR_STREAM_REFERENCE` (that script's output), `NEMOTRON_ASR_REFERENCE`
//! (`scripts/nemo-reference.py`'s, for the audio) and `NEMOTRON_ASR_MODEL_F32`. Without them
//! the test passes without checking anything. `NEMOTRON_ASR_STREAM_FILTER` limits it to the
//! references whose name contains it.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device};
use nemotron_asr::{Model, StreamConfig};

/// One recorded streaming run.
struct Reference {
    name: String,
    utterance: String,
    language: String,
    config: StreamConfig,
    tokens: Vec<u32>,
    frames: Vec<usize>,
    text: String,
}

fn numbers(meta: &serde_json::Value, field: &str) -> Result<Vec<u64>> {
    meta.get(field)
        .and_then(serde_json::Value::as_array)
        .with_context(|| format!("no {field}"))?
        .iter()
        .map(|v| v.as_u64().context(field.to_owned()))
        .collect()
}

fn references(dir: &Path) -> Result<Vec<Reference>> {
    let filter = std::env::var("NEMOTRON_ASR_STREAM_FILTER").unwrap_or_default();
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("reading {}", dir.display()))?
        .map(|e| e.map(|e| e.path()))
        .collect::<Result<_, _>>()?;
    files.retain(|p| p.extension().is_some_and(|e| e == "json"));
    files.sort();
    let mut out = Vec::new();
    for json in files {
        let name = json
            .file_stem()
            .context("file name")?
            .to_string_lossy()
            .into_owned();
        if !name.contains(&filter) {
            continue;
        }
        let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&json)?)?;
        let size = |field: &str| -> Result<usize> {
            Ok(usize::try_from(
                meta.get(field)
                    .and_then(serde_json::Value::as_u64)
                    .with_context(|| format!("{name}: no {field}"))?,
            )?)
        };
        let text = |field: &str| -> Result<String> {
            Ok(meta
                .get(field)
                .and_then(serde_json::Value::as_str)
                .with_context(|| format!("{name}: no {field}"))?
                .to_owned())
        };
        out.push(Reference {
            utterance: name.split('.').next().unwrap_or_default().to_owned(),
            language: text("lang")?,
            config: StreamConfig {
                left: size("left")?,
                chunk: size("chunk")?,
                right: size("right")?,
            },
            tokens: numbers(&meta, "tokens")?
                .into_iter()
                .map(u32::try_from)
                .collect::<Result<_, _>>()?,
            frames: numbers(&meta, "frames")?
                .into_iter()
                .map(usize::try_from)
                .collect::<Result<_, _>>()?,
            text: text("text")?,
            name,
        });
    }
    Ok(out)
}

fn audio(dir: &Path, r: &Reference) -> Result<Vec<f32>> {
    let path = dir
        .join(&r.language)
        .join(format!("{}.safetensors", r.utterance));
    let tensors = candle_core::safetensors::load(&path, &Device::Cpu)
        .with_context(|| format!("loading {}", path.display()))?;
    Ok(tensors.get("audio").context("no audio")?.to_vec1::<f32>()?)
}

/// Irregular piece sizes, like network packets: 37 ms to 600 ms at 16 kHz.
fn pieces(len: usize) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let (mut start, mut seed) = (0, 0x2545_f491_u32);
    while start < len {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        let size = 600 + (seed as usize) % 9000;
        out.push(start..(start + size).min(len));
        start += size;
    }
    out
}

#[test]
fn streaming_matches_nemo_in_f32() -> Result<()> {
    let (Some(stream_dir), Some(audio_dir), Some(model_dir)) = (
        std::env::var_os("NEMOTRON_ASR_STREAM_REFERENCE").map(PathBuf::from),
        std::env::var_os("NEMOTRON_ASR_REFERENCE").map(PathBuf::from),
        std::env::var_os("NEMOTRON_ASR_MODEL_F32").map(PathBuf::from),
    ) else {
        eprintln!("NEMOTRON_ASR_STREAM_REFERENCE, _REFERENCE or _MODEL_F32 unset; skipping");
        return Ok(());
    };
    let model = Model::load(&model_dir, &Device::Cpu, DType::F32)?;
    let references = references(&stream_dir)?;
    ensure!(!references.is_empty(), "no references");
    for r in &references {
        let samples = audio(&audio_dir, r)?;
        let mut stream = model.stream(r.config, &r.language)?;
        let mut steps = 0;
        for range in pieces(samples.len()) {
            stream.push(samples.get(range).context("piece")?);
            while stream.ready() {
                model.step(&mut stream)?;
                steps += 1;
            }
        }
        model.finish(&mut stream)?;
        let ids: Vec<u32> = stream.tokens().iter().map(|t| t.id).collect();
        let frames: Vec<usize> = stream
            .tokens()
            .iter()
            .map(|t| {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let frame = (t.time / nemotron_asr::stream::FRAME_SECONDS).round() as usize;
                frame
            })
            .collect();
        eprintln!("{} ({steps} steps): {}", r.name, stream.text());
        ensure!(
            ids == r.tokens,
            "{}: tokens differ\n ours: {}\nNeMo: {}",
            r.name,
            stream.text(),
            r.text
        );
        ensure!(
            r.frames.is_empty() || frames == r.frames,
            "{}: token frames differ\n ours: {frames:?}\nNeMo: {:?}",
            r.name,
            r.frames
        );
        ensure!(stream.text() == r.text, "{}: text differs", r.name);
    }
    Ok(())
}

#[test]
fn warm_up_runs_every_shape() -> Result<()> {
    let Some(model_dir) = std::env::var_os("NEMOTRON_ASR_MODEL_F32").map(PathBuf::from) else {
        eprintln!("NEMOTRON_ASR_MODEL_F32 unset; skipping");
        return Ok(());
    };
    let mut model = Model::load(&model_dir, &Device::Cpu, DType::F32)?;
    model.set_max_segment_seconds(3.0);
    let presets: Vec<StreamConfig> = StreamConfig::PRESETS.iter().map(|(_, c)| *c).collect();
    model.warm_up(&presets)?;
    Ok(())
}
