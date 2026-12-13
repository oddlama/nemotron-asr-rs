//! Command line for nemotron-asr: convert NVIDIA's `.nemo` checkpoint into a model
//! directory, and transcribe audio files with it.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device};
use clap::{Parser, Subcommand, ValueEnum};
use nemotron_asr::Model;

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Convert a `.nemo` checkpoint into a model directory (`config.json`, `model.safetensors`).
    Convert {
        /// The `.nemo` file.
        nemo: PathBuf,
        /// The directory to write.
        out: PathBuf,
        /// Dtype of the stored weights.
        #[arg(long, value_enum, default_value_t = Precision::F16)]
        dtype: Precision,
    },
    /// Transcribe 16 kHz mono WAV files.
    Transcribe {
        /// The converted model directory.
        #[arg(long)]
        model: PathBuf,
        /// Language of the speech (`de`, `en`, ...), or `auto`.
        #[arg(long, default_value = "auto")]
        language: String,
        /// Dtype of the encoder's matrix multiplications.
        #[arg(long, value_enum, default_value_t = Precision::F16)]
        dtype: Precision,
        /// Run on the CPU even if a GPU is available.
        #[arg(long)]
        cpu: bool,
        /// Longest audio encoded in one pass, in seconds; longer audio is split at quiet points.
        #[arg(long, default_value_t = nemotron_asr::model::DEFAULT_MAX_SEGMENT_SECONDS)]
        max_segment: f32,
        /// The WAV files.
        #[arg(required = true)]
        files: Vec<PathBuf>,
    },
}

/// A floating point precision for weights or computation.
#[derive(Clone, Copy, ValueEnum)]
enum Precision {
    F16,
    F32,
}

impl From<Precision> for DType {
    fn from(p: Precision) -> Self {
        match p {
            Precision::F16 => DType::F16,
            Precision::F32 => DType::F32,
        }
    }
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .with_writer(std::io::stderr)
        .init();
    match Cli::parse().command {
        Command::Convert { nemo, out, dtype } => {
            nemotron_asr::convert::convert_nemo(&nemo, &out, dtype.into())
                .with_context(|| format!("converting {}", nemo.display()))?;
        }
        Command::Transcribe {
            model,
            language,
            dtype,
            cpu,
            max_segment,
            files,
        } => {
            let device = if cpu {
                Device::Cpu
            } else {
                Device::cuda_if_available(0)?
            };
            let mut model = Model::load(&model, &device, dtype.into())
                .with_context(|| format!("loading {}", model.display()))?;
            model.set_max_segment_seconds(max_segment);
            for file in files {
                let samples = read_wav(&file, model.config().sample_rate)?;
                let start = Instant::now();
                let transcript = model
                    .transcribe(&samples, &language)
                    .with_context(|| format!("transcribing {}", file.display()))?;
                tracing::info!(file = %file.display(), elapsed = ?start.elapsed(), "transcribed");
                println!("{}", transcript.text);
            }
        }
    }
    Ok(())
}

/// Reads a mono WAV file at `sample_rate`, as samples in [-1, 1].
fn read_wav(path: &Path, sample_rate: u32) -> Result<Vec<f32>> {
    let mut reader =
        hound::WavReader::open(path).with_context(|| format!("opening {}", path.display()))?;
    let spec = reader.spec();
    if spec.channels != 1 || spec.sample_rate != sample_rate {
        bail!(
            "{}: {} channels at {} Hz, expected mono at {sample_rate} Hz",
            path.display(),
            spec.channels,
            spec.sample_rate
        );
    }
    let samples = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<Vec<_>, _>>()?,
        hound::SampleFormat::Int => {
            let scale = 2f32.powi(i32::from(spec.bits_per_sample) - 1);
            reader
                .samples::<i32>()
                .map(|s| {
                    s.map(|s| {
                        #[allow(clippy::cast_precision_loss)]
                        let s = s as f32;
                        s / scale
                    })
                })
                .collect::<Result<Vec<_>, _>>()?
        }
    };
    Ok(samples)
}
