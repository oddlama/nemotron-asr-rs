//! The few layers the model needs, on plain candle tensors.
//!
//! Activations stay in `f32` between layers. Only the weights of the large matrix
//! multiplications are kept in the model's compute dtype (`f16` on the GPU), and their inputs
//! are cast to it for the multiplication alone.

use std::collections::HashMap;
use std::path::Path;

use candle_core::{D, DType, Device, Tensor};

use crate::error::{Error, Result};

/// The converted model's tensors, by `NeMo`'s names.
///
/// Every lookup checks the shape, so a mismatched checkpoint fails at load time with the
/// tensor's name instead of somewhere inside a forward pass.
pub struct Weights {
    tensors: HashMap<String, Tensor>,
    path: std::path::PathBuf,
}

impl Weights {
    /// Reads a safetensors file onto `device`, keeping each tensor's stored dtype.
    ///
    /// # Errors
    /// If the file can't be read or isn't valid safetensors.
    pub fn load(path: &Path, device: &Device) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(|e| Error::io("reading", path, e))?;
        let tensors = candle_core::safetensors::load_buffer(&bytes, device)?;
        Ok(Self {
            tensors,
            path: path.to_owned(),
        })
    }

    /// The tensor `name` with the given shape, converted to `dtype`.
    ///
    /// # Errors
    /// If it's missing or has another shape.
    pub fn get(&self, name: &str, shape: &[usize], dtype: DType) -> Result<Tensor> {
        let tensor = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::Config(format!("{}: no tensor {name}", self.path.display())))?;
        if tensor.dims() != shape {
            return Err(Error::Config(format!(
                "{}: {name} has shape {:?}, expected {shape:?}",
                self.path.display(),
                tensor.dims()
            )));
        }
        Ok(tensor.to_dtype(dtype)?)
    }
}

/// A linear layer `y = x W^T + b`, with `W` in the compute dtype and `b` in `f32`.
pub struct Linear {
    weight: Tensor,
    bias: Option<Tensor>,
    dtype: DType,
}

impl Linear {
    /// Loads `{prefix}.weight` (`[out, in]`) and, if `bias`, `{prefix}.bias`.
    ///
    /// # Errors
    /// If a tensor is missing or has another shape.
    pub fn load(
        w: &Weights,
        prefix: &str,
        input: usize,
        output: usize,
        bias: bool,
        dtype: DType,
    ) -> Result<Self> {
        Self::from_weight(
            &w.get(&format!("{prefix}.weight"), &[output, input], dtype)?,
            w,
            prefix,
            bias,
            dtype,
        )
    }

    /// Loads a pointwise `Conv1d` (`[out, in, 1]`) as the linear layer it is.
    ///
    /// # Errors
    /// If a tensor is missing or has another shape.
    pub fn load_pointwise(
        w: &Weights,
        prefix: &str,
        input: usize,
        output: usize,
        dtype: DType,
    ) -> Result<Self> {
        let weight = w
            .get(&format!("{prefix}.weight"), &[output, input, 1], dtype)?
            .squeeze(2)?;
        Self::from_weight(&weight, w, prefix, true, dtype)
    }

    /// Builds the layer from a weight already transposed to `[in, out]`.
    #[must_use]
    pub fn from_parts(weight_transposed: Tensor, bias: Option<Tensor>, dtype: DType) -> Self {
        Self {
            weight: weight_transposed,
            bias,
            dtype,
        }
    }

    fn from_weight(
        weight: &Tensor,
        w: &Weights,
        prefix: &str,
        bias: bool,
        dtype: DType,
    ) -> Result<Self> {
        let output = weight.dim(0)?;
        let bias = if bias {
            Some(w.get(&format!("{prefix}.bias"), &[output], DType::F32)?)
        } else {
            None
        };
        Ok(Self {
            weight: weight.t()?.contiguous()?,
            bias,
            dtype,
        })
    }

    /// Applies the layer to the last dimension of `x` (`f32`), returning `f32`.
    ///
    /// # Errors
    /// On a shape mismatch.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = x
            .to_dtype(self.dtype)?
            .broadcast_matmul(&self.weight)?
            .to_dtype(DType::F32)?;
        Ok(match &self.bias {
            Some(b) => y.broadcast_add(b)?,
            None => y,
        })
    }
}

/// Layer normalization over the last dimension, in `f32`.
pub struct LayerNorm {
    weight: Tensor,
    bias: Tensor,
    epsilon: f32,
}

impl LayerNorm {
    /// Loads `{prefix}.weight` and `{prefix}.bias`.
    ///
    /// # Errors
    /// If a tensor is missing or has another shape.
    pub fn load(w: &Weights, prefix: &str, size: usize, epsilon: f32) -> Result<Self> {
        Ok(Self {
            weight: w.get(&format!("{prefix}.weight"), &[size], DType::F32)?,
            bias: w.get(&format!("{prefix}.bias"), &[size], DType::F32)?,
            epsilon,
        })
    }

    /// Normalizes `x` (`f32`).
    ///
    /// # Errors
    /// On a shape mismatch.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(candle_nn::ops::layer_norm(
            x,
            &self.weight,
            &self.bias,
            self.epsilon,
        )?)
    }
}

/// A depthwise 1-D convolution over time with "same" zero padding, on `[batch, time, channels]`.
///
/// One shifted multiply-add per tap: candle's grouped convolution would run one convolution
/// per channel.
pub struct DepthwiseConv1d {
    /// `[kernel, channels]`: tap `k` scales every channel of the input shifted by `k`.
    taps: Vec<Tensor>,
    bias: Tensor,
}

impl DepthwiseConv1d {
    /// Builds the convolution from a `[channels, 1, kernel]` weight and its bias.
    ///
    /// # Errors
    /// On a shape mismatch.
    pub fn new(weight: &Tensor, bias: Tensor) -> Result<Self> {
        let (channels, _, kernel) = weight.dims3()?;
        let weight = weight.reshape((channels, kernel))?.to_dtype(DType::F32)?;
        let taps = (0..kernel)
            .map(|k| weight.narrow(1, k, 1)?.reshape(channels))
            .collect::<candle_core::Result<Vec<_>>>()?;
        Ok(Self { taps, bias })
    }

    /// Convolves `x` (`[batch, time, channels]`, `f32`).
    ///
    /// # Errors
    /// On a shape mismatch.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let time = x.dim(1)?;
        let pad = self.taps.len() / 2;
        let padded = x.pad_with_zeros(1, pad, pad)?;
        let mut out = self.bias.broadcast_as(x.shape())?.contiguous()?;
        for (k, tap) in self.taps.iter().enumerate() {
            out = (out + padded.narrow(1, k, time)?.broadcast_mul(tap)?)?;
        }
        Ok(out)
    }
}

/// `a * sigmoid(b)` for the two halves of the last dimension.
///
/// # Errors
/// If the last dimension is odd.
pub fn glu(x: &Tensor) -> Result<Tensor> {
    let half = x.dim(D::Minus1)? / 2;
    let a = x.narrow(D::Minus1, 0, half)?;
    let b = x.narrow(D::Minus1, half, half)?;
    Ok((a * candle_nn::ops::sigmoid(&b)?)?)
}
