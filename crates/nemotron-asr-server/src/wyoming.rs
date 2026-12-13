//! A Wyoming speech-to-text server, as Home Assistant's Wyoming integration talks to it.
//!
//! Wyoming events are a JSON header line (`type`, and `data_length` / `payload_length` if
//! JSON data or a binary payload follow), then that many bytes of data and payload. A
//! transcription is `transcribe` (optional, with the language), `audio-start`,
//! `audio-chunk`s of PCM, `audio-stop`; the server answers `transcript`.

use anyhow::{Context, Result, bail};
use serde_json::{Map, Value, json};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};

use crate::engine::Engine;
use crate::languages;

/// The protocol version this speaks, as the Wyoming reference library sends it.
const VERSION: &str = "1.5.4";
/// Longest header line accepted.
const MAX_HEADER: usize = 64 * 1024;
/// Largest JSON data section accepted.
const MAX_DATA: usize = 1024 * 1024;
/// Largest payload of one event.
const MAX_PAYLOAD: usize = 4 * 1024 * 1024;
/// Most audio buffered for one transcription: about half an hour of 16 kHz 16-bit mono.
const MAX_AUDIO_BYTES: usize = 64 * 1024 * 1024;

/// One Wyoming event.
#[derive(Debug, Clone, PartialEq)]
pub struct Event {
    /// Its type, e.g. `audio-chunk`.
    pub kind: String,
    /// Its JSON data (an object, maybe empty).
    pub data: Map<String, Value>,
    /// Its binary payload.
    pub payload: Vec<u8>,
}

/// Reads the next event, or `None` at the end of the stream.
///
/// # Errors
/// On I/O errors, or a malformed or oversized event.
pub async fn read_event<R: AsyncBufReadExt + Unpin>(reader: &mut R) -> Result<Option<Event>> {
    let mut line = Vec::new();
    let read = (&mut *reader)
        .take(MAX_HEADER as u64 + 1)
        .read_until(b'\n', &mut line)
        .await?;
    if read == 0 {
        return Ok(None);
    }
    if line.len() > MAX_HEADER {
        bail!("event header longer than {MAX_HEADER} bytes");
    }
    let header: Value = serde_json::from_slice(&line).context("parsing an event header")?;
    let kind = header
        .get("type")
        .and_then(Value::as_str)
        .context("event without a type")?
        .to_owned();
    let mut data = header
        .get("data")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let length = |name: &str, max: usize| -> Result<usize> {
        let n = header.get(name).and_then(Value::as_u64).unwrap_or(0);
        let n = usize::try_from(n)
            .ok()
            .filter(|&n| n <= max)
            .with_context(|| format!("{name} {n} is too large"))?;
        Ok(n)
    };
    let (data_length, payload_length) = (
        length("data_length", MAX_DATA)?,
        length("payload_length", MAX_PAYLOAD)?,
    );
    if data_length > 0 {
        let mut bytes = vec![0; data_length];
        reader.read_exact(&mut bytes).await?;
        let extra: Map<String, Value> =
            serde_json::from_slice(&bytes).context("parsing event data")?;
        data.extend(extra);
    }
    let mut payload = vec![0; payload_length];
    reader.read_exact(&mut payload).await?;
    Ok(Some(Event {
        kind,
        data,
        payload,
    }))
}

/// Writes an event with JSON data and no payload.
///
/// # Errors
/// On I/O errors.
pub async fn write_event<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
    kind: &str,
    data: &Value,
) -> Result<()> {
    let data = serde_json::to_vec(data)?;
    let header = json!({ "type": kind, "version": VERSION, "data_length": data.len() });
    let mut bytes = serde_json::to_vec(&header)?;
    bytes.push(b'\n');
    bytes.extend_from_slice(&data);
    writer.write_all(&bytes).await?;
    writer.flush().await?;
    Ok(())
}

/// The `info` answer to `describe`.
fn info(engine: &Engine) -> Value {
    let attribution = json!({ "name": "NVIDIA", "url": "https://huggingface.co/nvidia/nemotron-labs-unified-asr-0.6b" });
    let languages: Vec<&str> = languages::codes().collect();
    json!({
        "asr": [{
            "name": "nemotron-asr",
            "description": "Nemotron-Labs-Unified-ASR in candle",
            "attribution": { "name": "nemotron-asr-rs", "url": "https://github.com/oddlama/nemotron-asr-rs" },
            "installed": true,
            "version": env!("CARGO_PKG_VERSION"),
            "supports_transcript_streaming": false,
            "models": [{
                "name": engine.model_id,
                "description": "Multilingual speech recognition with punctuation (25 European languages)",
                "attribution": attribution,
                "installed": true,
                "version": Value::Null,
                "languages": languages,
            }],
        }],
    })
}

/// The format of the audio being received.
struct AudioFormat {
    rate: u32,
    width: usize,
    channels: usize,
}

impl AudioFormat {
    fn from_data(data: &Map<String, Value>) -> Option<Self> {
        let number = |key: &str| data.get(key).and_then(Value::as_u64);
        Some(Self {
            rate: u32::try_from(number("rate")?).ok()?,
            width: usize::try_from(number("width")?).ok()?,
            channels: usize::try_from(number("channels")?).ok()?,
        })
    }
}

/// Serves Wyoming clients until the listener fails.
///
/// # Errors
/// If accepting connections fails.
pub async fn serve(listener: TcpListener, engine: Engine) -> Result<()> {
    loop {
        let (stream, peer) = listener.accept().await?;
        let engine = engine.clone();
        tokio::spawn(async move {
            if let Err(e) = handle(stream, &engine).await {
                tracing::debug!(%peer, error = format!("{e:#}"), "wyoming connection ended");
            }
        });
    }
}

async fn handle(stream: TcpStream, engine: &Engine) -> Result<()> {
    let (read, mut write) = stream.into_split();
    let mut reader = BufReader::new(read);
    let mut language = engine.default_language.clone();
    let mut format: Option<AudioFormat> = None;
    let mut audio = Vec::new();
    while let Some(event) = read_event(&mut reader).await? {
        match event.kind.as_str() {
            "describe" => write_event(&mut write, "info", &info(engine)).await?,
            "ping" => {
                write_event(
                    &mut write,
                    "pong",
                    &json!({ "text": event.data.get("text") }),
                )
                .await?;
            }
            "transcribe" => {
                if let Some(requested) = event.data.get("language").and_then(Value::as_str) {
                    if engine.knows_language(requested) {
                        requested.clone_into(&mut language);
                    } else {
                        tracing::warn!(language = requested, "unknown language, using {language}");
                    }
                }
            }
            "audio-start" => {
                audio.clear();
                format = AudioFormat::from_data(&event.data);
            }
            "audio-chunk" => {
                if format.is_none() {
                    format = AudioFormat::from_data(&event.data);
                }
                if audio.len() + event.payload.len() > MAX_AUDIO_BYTES {
                    bail!("more than {MAX_AUDIO_BYTES} bytes of audio");
                }
                audio.extend_from_slice(&event.payload);
            }
            "audio-stop" => {
                let f = format.take().context("audio without a format")?;
                if f.width != 2 {
                    bail!("{}-byte samples; only 16-bit PCM is supported", f.width);
                }
                let samples = nemotron_asr::audio::pcm_s16le(
                    &audio,
                    f.channels,
                    f.rate,
                    engine.sample_rate(),
                )?;
                audio.clear();
                let text = match engine.transcribe(samples, language.clone()).await {
                    Ok(transcript) => transcript.text,
                    Err(e) => {
                        tracing::warn!(error = format!("{e:#}"), "transcription failed");
                        String::new()
                    }
                };
                write_event(
                    &mut write,
                    "transcript",
                    &json!({ "text": text, "language": language }),
                )
                .await?;
                language.clone_from(&engine.default_language);
            }
            _ => {}
        }
    }
    Ok(())
}
