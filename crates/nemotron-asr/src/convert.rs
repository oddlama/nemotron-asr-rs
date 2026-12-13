//! Converts NVIDIA's `.nemo` checkpoint into this crate's model directory: `config.json` and
//! `model.safetensors`.
//!
//! The `.nemo` file is a tar archive with `model_config.yaml` and a `PyTorch`
//! `model_weights.ckpt`. Conversion keeps `NeMo`'s tensor names, drops what inference doesn't
//! use, folds each convolution module's batch norm into its depthwise convolution, and
//! stores the weights in the requested dtype. The frontend's window and filterbank stay
//! `f32`.

use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor};

use crate::config::ModelConfig;
use crate::error::{Error, Result};

/// File name of the converted weights in a model directory.
pub const WEIGHTS_FILE: &str = "model.safetensors";
/// File name of the converted config in a model directory.
pub const CONFIG_FILE: &str = "config.json";
/// Epsilon of the batch norms folded at conversion (`PyTorch`'s `BatchNorm1d` default).
const BATCH_NORM_EPSILON: f64 = 1e-5;

/// Converts `nemo` into `out_dir`, creating it if needed.
///
/// # Errors
/// If the archive can't be read, describes another architecture, or lacks a tensor.
pub fn convert_nemo(nemo: &Path, out_dir: &Path, dtype: DType) -> Result<ModelConfig> {
    std::fs::create_dir_all(out_dir).map_err(|e| Error::io("creating", out_dir, e))?;
    let (yaml, checkpoint) = unpack(nemo, out_dir)?;
    let config = ModelConfig::from_nemo_yaml(&yaml)?;
    tracing::info!(nemo = %nemo.display(), "reading the checkpoint");
    let tensors: HashMap<String, Tensor> = candle_core::pickle::read_all(checkpoint.path())?
        .into_iter()
        .collect();
    drop(checkpoint);
    let converted = convert_tensors(&tensors, &config, dtype)?;
    let weights = out_dir.join(WEIGHTS_FILE);
    candle_core::safetensors::save(&converted, &weights)?;
    config.save(&out_dir.join(CONFIG_FILE))?;
    tracing::info!(out = %out_dir.display(), tensors = converted.len(), ?dtype, "converted");
    Ok(config)
}

/// Reads the config from the archive and copies the checkpoint into a temporary file in
/// `scratch`, which the `PyTorch` reader needs as a path.
fn unpack(nemo: &Path, scratch: &Path) -> Result<(String, tempfile::NamedTempFile)> {
    let archive_error = |message: String| Error::Archive {
        path: nemo.to_owned(),
        message,
    };
    let file = std::fs::File::open(nemo).map_err(|e| Error::io("opening", nemo, e))?;
    let mut archive = tar::Archive::new(file);
    let (mut yaml, mut checkpoint) = (None, None);
    let entries = archive
        .entries()
        .map_err(|e| Error::io("reading", nemo, e))?;
    for entry in entries {
        let mut entry = entry.map_err(|e| Error::io("reading", nemo, e))?;
        let name: PathBuf = entry
            .path()
            .map_err(|e| Error::io("reading", nemo, e))?
            .into_owned();
        match name.file_name().and_then(|n| n.to_str()) {
            Some("model_config.yaml") => {
                let mut text = String::new();
                entry
                    .read_to_string(&mut text)
                    .map_err(|e| Error::io("reading", nemo, e))?;
                yaml = Some(text);
            }
            Some("model_weights.ckpt") => {
                let mut tmp = tempfile::NamedTempFile::new_in(scratch)
                    .map_err(|e| Error::io("creating a file in", scratch, e))?;
                std::io::copy(&mut entry, &mut tmp)
                    .map_err(|e| Error::io("writing", tmp.path(), e))?;
                checkpoint = Some(tmp);
            }
            _ => {}
        }
    }
    Ok((
        yaml.ok_or_else(|| archive_error("no model_config.yaml".into()))?,
        checkpoint.ok_or_else(|| archive_error("no model_weights.ckpt".into()))?,
    ))
}

fn convert_tensors(
    source: &HashMap<String, Tensor>,
    config: &ModelConfig,
    dtype: DType,
) -> Result<HashMap<String, Tensor>> {
    let get = |name: &str| {
        source
            .get(name)
            .cloned()
            .ok_or_else(|| Error::Config(format!("the checkpoint has no tensor {name}")))
    };
    let mut out = HashMap::new();
    out.insert(
        "frontend.window".to_owned(),
        get("preprocessor.featurizer.window")?.to_dtype(DType::F32)?,
    );
    out.insert(
        "frontend.filterbank".to_owned(),
        get("preprocessor.featurizer.fb")?
            .squeeze(0)?
            .to_dtype(DType::F32)?,
    );
    for (name, tensor) in source {
        let keep = name.starts_with("encoder.")
            || name.starts_with("decoder.")
            || name.starts_with("joint.")
            || name.starts_with("prompt_kernel.");
        if !keep || name.contains(".batch_norm.") || name.contains(".depthwise_conv.") {
            continue;
        }
        out.insert(name.clone(), tensor.to_dtype(dtype)?);
    }
    for layer in 0..config.encoder.n_layers {
        let p = format!("encoder.layers.{layer}.conv");
        let (weight, bias) = fold_batch_norm(
            &get(&format!("{p}.depthwise_conv.weight"))?,
            &get(&format!("{p}.depthwise_conv.bias"))?,
            &get(&format!("{p}.batch_norm.weight"))?,
            &get(&format!("{p}.batch_norm.bias"))?,
            &get(&format!("{p}.batch_norm.running_mean"))?,
            &get(&format!("{p}.batch_norm.running_var"))?,
        )?;
        out.insert(
            format!("{p}.depthwise_conv.weight"),
            weight.to_dtype(dtype)?,
        );
        out.insert(format!("{p}.depthwise_conv.bias"), bias.to_dtype(dtype)?);
    }
    Ok(out)
}

/// Folds an inference-mode batch norm into the convolution before it, in `f32`:
/// `scale = gamma / sqrt(var + eps)`, `w' = w * scale`, `b' = (b - mean) * scale + beta`.
fn fold_batch_norm(
    weight: &Tensor,
    bias: &Tensor,
    gamma: &Tensor,
    beta: &Tensor,
    mean: &Tensor,
    var: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let f = |t: &Tensor| {
        t.to_dtype(DType::F32)
            .and_then(|t| t.to_device(&Device::Cpu))
    };
    let scale = (f(gamma)? / (f(var)? + BATCH_NORM_EPSILON)?.sqrt()?)?;
    let channels = scale.dim(0)?;
    let weight = f(weight)?.broadcast_mul(&scale.reshape((channels, 1, 1))?)?;
    let bias = ((f(bias)? - f(mean)?)? * &scale)?.add(&f(beta)?)?;
    Ok((weight, bias))
}
