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

use nemotron_asr::audio::{StreamResampler, s16le_mono};

use crate::engine::{Engine, FinalPass, LiveStream};
use crate::languages;

/// The protocol version this speaks, as the Wyoming reference library sends it.
const VERSION: &str = "1.5.4";
/// Longest header line accepted.
const MAX_HEADER: usize = 64 * 1024;
/// Largest JSON data section accepted.
const MAX_DATA: usize = 1024 * 1024;
/// Largest payload of one event.
const MAX_PAYLOAD: usize = 4 * 1024 * 1024;
/// Longest audio of one transcription.
const MAX_AUDIO_SECONDS: usize = 30 * 60;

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
            "supports_transcript_streaming": true,
            "models": [{
                "name": engine.settings().model_id,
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

/// One transcription between `audio-start` and `audio-stop`.
struct Utterance {
    channels: usize,
    resampler: StreamResampler,
    /// Everything received, at the model's rate, for the final pass.
    audio: Vec<f32>,
    /// The stream for partial transcripts; `None` if no stream was free or it failed.
    live: Option<LiveStream>,
    language: String,
    /// The text of the last `transcript-chunk`.
    sent: String,
}

impl Utterance {
    fn start(engine: &Engine, format: &AudioFormat, language: String) -> Result<Self> {
        if format.width != 2 {
            bail!(
                "{}-byte samples; only 16-bit PCM is supported",
                format.width
            );
        }
        let live = match engine.open_stream(engine.settings().stream, &language) {
            Ok(live) => Some(live),
            Err(e) => {
                tracing::warn!(error = format!("{e:#}"), "transcribing without streaming");
                None
            }
        };
        Ok(Self {
            channels: format.channels,
            resampler: StreamResampler::new(format.rate, engine.sample_rate())?,
            audio: Vec::new(),
            live,
            language,
            sent: String::new(),
        })
    }

    fn take(&mut self, samples: &[f32], sample_rate: u32) -> Result<()> {
        if self.audio.len() + samples.len() > MAX_AUDIO_SECONDS * sample_rate as usize {
            bail!("more than {MAX_AUDIO_SECONDS} s of audio");
        }
        self.audio.extend_from_slice(samples);
        if let Some(live) = self.live.as_mut() {
            live.push(samples);
        }
        Ok(())
    }

    /// Decodes what's ready; the text so far if it grew.
    async fn advance(&mut self) -> Option<String> {
        let live = self.live.as_mut()?;
        if let Err(e) = live.advance().await {
            tracing::warn!(error = format!("{e:#}"), "streaming failed");
            self.live = None;
            return None;
        }
        let text = live.stream()?.text();
        if text == self.sent {
            return None;
        }
        self.sent.clone_from(&text);
        Some(text)
    }

    /// The final transcript.
    async fn finish(mut self, engine: &Engine) -> String {
        if engine.settings().final_pass == FinalPass::Streaming
            && let Some(live) = self.live.as_mut()
        {
            match live.finish().await {
                Ok(_) => {
                    return live
                        .stream()
                        .map(nemotron_asr::Stream::text)
                        .unwrap_or_default();
                }
                Err(e) => tracing::warn!(error = format!("{e:#}"), "streaming failed"),
            }
        }
        self.live = None;
        match engine.transcribe(self.audio, self.language).await {
            Ok(transcript) => transcript.text,
            Err(e) => {
                tracing::warn!(error = format!("{e:#}"), "transcription failed");
                String::new()
            }
        }
    }
}

async fn handle(stream: TcpStream, engine: &Engine) -> Result<()> {
    let (read, mut write) = stream.into_split();
    let mut reader = BufReader::new(read);
    let default_language = &engine.settings().default_language;
    let mut language = default_language.clone();
    let mut utterance: Option<Utterance> = None;
    let rate = engine.sample_rate();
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
            "audio-start" | "audio-chunk" => {
                let current = match utterance.as_mut() {
                    Some(current) if event.kind == "audio-chunk" => current,
                    _ => {
                        let format = AudioFormat::from_data(&event.data)
                            .context("audio without rate, width and channels")?;
                        let started = Utterance::start(engine, &format, language.clone())?;
                        if started.live.is_some() {
                            write_event(
                                &mut write,
                                "transcript-start",
                                &json!({ "language": language }),
                            )
                            .await?;
                        }
                        utterance.insert(started)
                    }
                };
                if event.payload.is_empty() {
                    continue;
                }
                let samples = current
                    .resampler
                    .push(&s16le_mono(&event.payload, current.channels))?;
                current.take(&samples, rate)?;
                if let Some(text) = current.advance().await {
                    write_event(&mut write, "transcript-chunk", &json!({ "text": text })).await?;
                }
            }
            "audio-stop" => {
                let mut current = utterance.take().context("audio-stop without audio")?;
                let rest = current.resampler.flush()?;
                current.take(&rest, rate)?;
                let streaming = current.live.is_some();
                let text = current.finish(engine).await;
                write_event(
                    &mut write,
                    "transcript",
                    &json!({ "text": text, "language": language }),
                )
                .await?;
                if streaming {
                    write_event(&mut write, "transcript-stop", &json!({})).await?;
                }
                language.clone_from(default_language);
            }
            _ => {}
        }
    }
    Ok(())
}
