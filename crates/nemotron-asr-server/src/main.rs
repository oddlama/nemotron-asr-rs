//! OpenAI-compatible and Wyoming speech-to-text server for NVIDIA's Nemotron-Labs-Unified-ASR.

use std::net::SocketAddr;
use std::path::PathBuf;

use anyhow::{Context, Result};
use candle_core::{DType, Device};
use clap::{Parser, ValueEnum};
use nemotron_asr::Model;
use nemotron_asr_server::engine::Engine;
use nemotron_asr_server::{openai, wyoming};

#[derive(Parser)]
#[command(version, about)]
struct Args {
    /// The converted model directory (`nemotron-asr convert`).
    #[arg(long, env = "NEMOTRON_ASR_MODEL")]
    model: PathBuf,
    /// Address of the OpenAI-compatible HTTP API.
    #[arg(long, default_value = "127.0.0.1:8090", env = "NEMOTRON_ASR_LISTEN")]
    listen: SocketAddr,
    /// Address of the Wyoming server; none if unset.
    #[arg(long, env = "NEMOTRON_ASR_WYOMING")]
    wyoming: Option<SocketAddr>,
    /// The id clients see in `/v1/models` and Wyoming's `info`.
    #[arg(long, default_value = "nemotron-labs-unified-asr-0.6b")]
    model_id: String,
    /// Language when a request names none (`de`, `en`, ...), or `auto`.
    #[arg(long, default_value = "auto")]
    language: String,
    /// Dtype of the encoder's matrix multiplications.
    #[arg(long, value_enum, default_value_t = Precision::F16)]
    dtype: Precision,
    /// CUDA device ordinal, unless `--cpu`.
    #[arg(long, default_value_t = 0)]
    cuda_device: usize,
    /// Run on the CPU.
    #[arg(long)]
    cpu: bool,
    /// Longest audio encoded in one pass, in seconds; longer audio is split at quiet points.
    #[arg(long, default_value_t = nemotron_asr::model::DEFAULT_MAX_SEGMENT_SECONDS)]
    max_segment: f32,
    /// Largest accepted upload, in MiB.
    #[arg(long, default_value_t = 256)]
    max_upload_mib: usize,
}

/// A floating point precision.
#[derive(Clone, Copy, ValueEnum)]
enum Precision {
    F16,
    F32,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();
    let args = Args::parse();
    let device = if args.cpu {
        Device::Cpu
    } else {
        Device::new_cuda(args.cuda_device).context("opening the CUDA device (or pass --cpu)")?
    };
    let dtype = match args.dtype {
        Precision::F16 => DType::F16,
        Precision::F32 => DType::F32,
    };
    let model_dir = args.model.clone();
    let mut model = tokio::task::spawn_blocking(move || Model::load(&model_dir, &device, dtype))
        .await?
        .with_context(|| format!("loading {}", args.model.display()))?;
    model.set_max_segment_seconds(args.max_segment);
    if model.config().prompt_index(&args.language).is_err() {
        anyhow::bail!("the model has no prompt for --language {:?}", args.language);
    }
    let engine = Engine::new(model, args.language, args.model_id);

    let http = tokio::net::TcpListener::bind(args.listen)
        .await
        .with_context(|| format!("listening on {}", args.listen))?;
    tracing::info!(address = %args.listen, "OpenAI-compatible API");
    let app = openai::router(engine.clone(), args.max_upload_mib * 1024 * 1024);
    let http = axum::serve(http, app).with_graceful_shutdown(shutdown());

    match args.wyoming {
        Some(address) => {
            let listener = tokio::net::TcpListener::bind(address)
                .await
                .with_context(|| format!("listening on {address}"))?;
            tracing::info!(%address, "Wyoming");
            tokio::select! {
                result = http => result.context("serving HTTP")?,
                result = wyoming::serve(listener, engine) => result.context("serving Wyoming")?,
            }
        }
        None => http.await.context("serving HTTP")?,
    }
    Ok(())
}

/// Resolves on SIGINT or SIGTERM.
async fn shutdown() {
    let interrupt = tokio::signal::ctrl_c();
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut signal) => {
                signal.recv().await;
            }
            Err(e) => {
                tracing::warn!(error = %e, "can't listen for SIGTERM");
                std::future::pending::<()>().await;
            }
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = interrupt => {},
        () = terminate => {},
    }
    tracing::info!("shutting down");
}
