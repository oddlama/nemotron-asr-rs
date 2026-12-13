//! OpenAI-compatible and Wyoming speech-to-text server for NVIDIA's Nemotron-Labs-Unified-ASR.

use std::net::SocketAddr;
use std::path::PathBuf;

use anyhow::{Context, Result};
use candle_core::{DType, Device};
use clap::{Parser, ValueEnum};
use nemotron_asr::{Model, StreamConfig};
use nemotron_asr_server::engine::{Engine, FinalPass, Settings};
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
    /// Streaming latency unless a client asks for another: `minimal` (0.16 s), `low` (0.56 s),
    /// `medium` (1.12 s), `high` (2.08 s), or `LEFT,CHUNK,RIGHT` context in seconds.
    #[arg(long, default_value = "low")]
    stream_latency: StreamConfig,
    /// Most streams (Wyoming transcriptions, Realtime items) at once.
    #[arg(long, default_value_t = 16, value_parser = clap::value_parser!(u16).range(1..))]
    max_streams: u16,
    /// Where the final transcript of streamed audio comes from.
    #[arg(long, value_enum, default_value_t = FinalPass::Offline)]
    final_pass: FinalPass,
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
    let (max_segment, stream) = (args.max_segment, args.stream_latency);
    let model = tokio::task::spawn_blocking(move || -> Result<Model> {
        let mut model = Model::load(&model_dir, &device, dtype)?;
        model.set_max_segment_seconds(max_segment);
        prepare_device(&model, &device, stream)?;
        Ok(model)
    })
    .await?
    .with_context(|| format!("loading {}", args.model.display()))?;
    if model.config().prompt_index(&args.language).is_err() {
        anyhow::bail!("the model has no prompt for --language {:?}", args.language);
    }
    tracing::info!(
        latency = format!("{:.2} s", args.stream_latency.latency_seconds()),
        context = %args.stream_latency,
        max_streams = args.max_streams,
        final_pass = ?args.final_pass,
        "streaming"
    );
    let engine = Engine::new(
        model,
        Settings {
            default_language: args.language,
            model_id: args.model_id,
            stream: args.stream_latency,
            max_streams: args.max_streams.into(),
            final_pass: args.final_pass,
        },
    );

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

/// On a CUDA device: makes the memory pool keep its memory, then runs the largest computations
/// once, so requests never allocate from the driver and the first one is as fast as any.
#[cfg(feature = "cuda")]
fn prepare_device(model: &Model, device: &Device, stream: StreamConfig) -> Result<()> {
    if !device.is_cuda() {
        return Ok(());
    }
    if !nemotron_asr::cuda::retain_memory(device).context("configuring the memory pool")? {
        tracing::warn!("the device has no memory pool; memory is allocated per request");
    }
    let started = std::time::Instant::now();
    let mut streams: Vec<StreamConfig> = StreamConfig::PRESETS.iter().map(|(_, c)| *c).collect();
    if !streams.contains(&stream) {
        streams.push(stream);
    }
    model.warm_up(&streams).context("warming up")?;
    if let Some(usage) = nemotron_asr::cuda::pool_usage(device)? {
        tracing::info!(
            reserved_mib = usage.reserved >> 20,
            peak_mib = usage.used_high >> 20,
            elapsed = ?started.elapsed(),
            "reserved GPU memory"
        );
    }
    Ok(())
}

/// Without CUDA there's nothing to prepare.
#[cfg(not(feature = "cuda"))]
#[allow(clippy::unnecessary_wraps)]
fn prepare_device(_model: &Model, _device: &Device, _stream: StreamConfig) -> Result<()> {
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
