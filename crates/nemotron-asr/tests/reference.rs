//! Compares every intermediate result against `NeMo`'s, from tensors that
//! `scripts/nemo-reference.py` recorded.
//!
//! Needs `NEMOTRON_ASR_REFERENCE` (the script's output, one directory per language) and
//! `NEMOTRON_ASR_MODEL_F32` (a model converted with `--dtype f32`). `NEMOTRON_ASR_MODEL_F16`
//! adds the same check for half precision, with looser tolerances. Without them the tests
//! pass without checking anything, so `cargo test` works without the 2.4 GB checkpoint.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use candle_core::{DType, Device, Tensor};
use nemotron_asr::Model;

/// One recorded utterance.
struct Reference {
    name: String,
    language: String,
    text: String,
    tokens: Vec<u32>,
    tensors: HashMap<String, Tensor>,
}

fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name).map(PathBuf::from)
}

fn references(dir: &Path) -> Result<Vec<Reference>> {
    let mut out = Vec::new();
    let mut files: Vec<PathBuf> = Vec::new();
    for language in std::fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        for file in std::fs::read_dir(language?.path())? {
            let path = file?.path();
            if path.extension().is_some_and(|e| e == "json") {
                files.push(path);
            }
        }
    }
    files.sort();
    for json in files {
        let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&json)?)?;
        let tensors =
            candle_core::safetensors::load(json.with_extension("safetensors"), &Device::Cpu)?;
        let field = |name: &str| {
            meta.get(name)
                .with_context(|| format!("{}: no {name}", json.display()))
        };
        let tokens = field("tokens")?
            .as_array()
            .context("tokens")?
            .iter()
            .map(|t| {
                t.as_u64()
                    .and_then(|t| u32::try_from(t).ok())
                    .context("token")
            })
            .collect::<Result<_>>()?;
        out.push(Reference {
            name: json
                .file_stem()
                .and_then(|s| s.to_str())
                .context("name")?
                .to_owned(),
            language: field("lang")?.as_str().context("lang")?.to_owned(),
            text: field("text")?.as_str().context("text")?.to_owned(),
            tokens,
            tensors,
        });
    }
    ensure!(!out.is_empty(), "no references in {}", dir.display());
    Ok(out)
}

/// The largest absolute difference relative to the reference's largest magnitude.
fn relative_error(ours: &Tensor, reference: &Tensor) -> Result<f32> {
    let ours = ours.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
    ensure!(
        ours.dims() == reference.dims(),
        "shape {:?} vs {:?}",
        ours.dims(),
        reference.dims()
    );
    let difference = (&ours - reference)?.abs()?.max_all()?.to_scalar::<f32>()?;
    let scale = reference.abs()?.max_all()?.to_scalar::<f32>()?;
    Ok(difference / scale.max(f32::MIN_POSITIVE))
}

fn reference_tensor<'a>(r: &'a Reference, name: &str) -> Result<&'a Tensor> {
    r.tensors
        .get(name)
        .with_context(|| format!("{}: no {name}", r.name))
}

/// Runs every reference through the model, checking the intermediate results against
/// `tolerance` and the tokens exactly.
fn check(model_dir: &Path, dtype: DType, tolerance: f32) -> Result<()> {
    let Some(dir) = env_path("NEMOTRON_ASR_REFERENCE") else {
        eprintln!("NEMOTRON_ASR_REFERENCE isn't set, not comparing against NeMo");
        return Ok(());
    };
    let model = Model::load(model_dir, &Device::Cpu, dtype)?;
    let mut failures = Vec::new();
    for r in references(&dir)? {
        let audio = reference_tensor(&r, "audio")?.to_vec1::<f32>()?;
        let trace = model.trace(&audio, &r.language)?;
        let f = &trace.features;
        let features = Tensor::from_slice(&f.data, (f.n_mels, f.frames), &Device::Cpu)?;
        let mut errors = vec![
            (
                "features",
                relative_error(&features, reference_tensor(&r, "features")?)?,
            ),
            (
                "subsampling",
                relative_error(
                    &trace.encoder.subsampled.squeeze(0)?,
                    reference_tensor(&r, "pre_encode")?,
                )?,
            ),
        ];
        for (i, layer) in trace.encoder.layers.iter().enumerate() {
            let reference = reference_tensor(&r, &format!("layer.{i}"))?;
            errors.push(("layer", relative_error(&layer.squeeze(0)?, reference)?));
        }
        let prompted = trace.prompted.squeeze(0)?.t()?;
        errors.push((
            "prompted",
            relative_error(&prompted, reference_tensor(&r, "encoded")?)?,
        ));
        let worst = errors.iter().map(|(_, e)| *e).fold(0.0, f32::max);
        eprintln!(
            "{}: worst relative error {worst:.2e}, text {:?}",
            r.name, trace.transcript.text
        );
        for (what, error) in &errors {
            if *error > tolerance {
                failures.push(format!("{}: {what} differs by {error:.2e}", r.name));
            }
        }
        let tokens: Vec<u32> = trace.transcript.tokens.iter().map(|t| t.id).collect();
        if tokens != r.tokens || trace.transcript.text != r.text {
            failures.push(format!(
                "{}: decoded {:?}, NeMo decoded {:?}",
                r.name, trace.transcript.text, r.text
            ));
        }
    }
    if !failures.is_empty() {
        bail!("{}", failures.join("\n"));
    }
    Ok(())
}

#[test]
fn matches_nemo_in_f32() -> Result<()> {
    match env_path("NEMOTRON_ASR_MODEL_F32") {
        Some(dir) => check(&dir, DType::F32, 2e-4),
        None => Ok(()),
    }
}

#[test]
fn matches_nemo_in_f16() -> Result<()> {
    match env_path("NEMOTRON_ASR_MODEL_F16") {
        Some(dir) => check(&dir, DType::F16, 5e-2),
        None => Ok(()),
    }
}
