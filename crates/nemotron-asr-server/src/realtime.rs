//! `OpenAI`'s Realtime API for transcription: `GET /v1/realtime` upgrades to a WebSocket that
//! takes `input_audio_buffer.append`s and answers with
//! `conversation.item.input_audio_transcription.delta`s as the stream decodes, and a
//! `...completed` per item (utterance).
//!
//! Sessions are transcription sessions only, configured by `session.update` (the GA shape,
//! `session.type = "transcription"`) or `transcription_session.update` (the beta shape).
//! Audio is `audio/pcm` (24 kHz by default; other rates are accepted too), `audio/pcmu` or
//! `audio/pcma`. `delay` picks the streaming latency. Items end on `input_audio_buffer.commit`,
//! or with turn detection: speech starts with an item's first token, and ends when the last
//! `silence_duration_ms` of decoded audio hold no token and are quiet, at least 20 dB below the
//! item's speech (or a while without tokens, in a noisy room). `semantic_vad` waits less after
//! a sentence ends, by `eagerness`. `prompt`, `keywords`, `threshold` and noise reduction are
//! ignored.

use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::Result;
use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::response::Response;
use base64::Engine as _;
use base64::prelude::BASE64_STANDARD;
use futures_util::{SinkExt, StreamExt};
use nemotron_asr::audio::{StreamResampler, alaw, mulaw, s16le_mono};
use nemotron_asr::{StreamConfig, TimedToken};
use serde_json::{Value, json};

use crate::engine::{Engine, FinalPass, LiveStream};

/// Largest client message: `OpenAI` takes up to 15 MiB of audio per append.
const MAX_MESSAGE: usize = 16 * 1024 * 1024;
/// Client messages received but not handled yet; minutes of audio in 100 ms appends. Past
/// that, reading waits (and stops answering pings).
const MAX_QUEUED: usize = 4096;
/// Longest item whose audio is kept for the final pass; a longer one keeps its streamed text.
const MAX_ITEM_SECONDS: f32 = 20.0 * 60.0;
/// Audio kept before an item's first token: the start of the first word, and then some.
const BEFORE_SPEECH_SECONDS: f32 = 3.0;
/// Shortest audio a manual commit takes, as with `OpenAI`.
const MIN_COMMIT_SECONDS: f32 = 0.1;
/// Seconds per frame of the level meter.
const LEVEL_SECONDS: f32 = 0.02;
/// How far below the speech level audio counts as quiet: 20 dB.
const QUIET_RATIO: f32 = 0.1;
/// Audio this quiet always counts as quiet: -60 dBFS.
const QUIET_FLOOR: f32 = 0.001;
/// Seconds without a token that end a turn even if the room isn't quiet, beyond the silence.
const NOISY_EXTRA_SECONDS: f32 = 2.0;

/// Distinguishes sessions in ids.
static SESSIONS: AtomicU64 = AtomicU64::new(0);

/// `GET /v1/realtime`: upgrades to a transcription session.
pub async fn upgrade(ws: WebSocketUpgrade, State(engine): State<Engine>) -> Response {
    ws.protocols(["realtime"])
        .max_message_size(MAX_MESSAGE)
        .on_upgrade(move |socket| async move {
            let mut session = match Session::new(engine) {
                Ok(session) => session,
                Err(e) => {
                    tracing::warn!(error = format!("{e:#}"), "can't start a realtime session");
                    return;
                }
            };
            let id = session.id.clone();
            tracing::debug!(session = id, "realtime session opened");
            if let Err(e) = session.run(socket).await {
                tracing::debug!(
                    session = id,
                    error = format!("{e:#}"),
                    "realtime session ended"
                );
            }
        })
}

/// How the client sends audio.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Encoding {
    /// Little-endian 16-bit PCM, mono.
    Pcm(u32),
    /// G.711 µ-law at 8 kHz.
    Mulaw,
    /// G.711 A-law at 8 kHz.
    Alaw,
}

impl Encoding {
    fn rate(self) -> u32 {
        match self {
            Self::Pcm(rate) => rate,
            Self::Mulaw | Self::Alaw => 8000,
        }
    }

    fn decode(self, bytes: &[u8]) -> Vec<f32> {
        match self {
            Self::Pcm(_) => s16le_mono(bytes, 1),
            Self::Mulaw => mulaw(bytes),
            Self::Alaw => alaw(bytes),
        }
    }

    /// The GA format object.
    fn format(self) -> Value {
        match self {
            Self::Pcm(rate) => json!({ "type": "audio/pcm", "rate": rate }),
            Self::Mulaw => json!({ "type": "audio/pcmu" }),
            Self::Alaw => json!({ "type": "audio/pcma" }),
        }
    }

    /// The beta format name.
    fn name(self) -> &'static str {
        match self {
            Self::Pcm(_) => "pcm16",
            Self::Mulaw => "g711_ulaw",
            Self::Alaw => "g711_alaw",
        }
    }

    fn parse(value: &Value) -> Result<Self, String> {
        let kind = value
            .as_str()
            .or_else(|| value.get("type").and_then(Value::as_str))
            .ok_or("an audio format needs a type")?;
        Ok(match kind {
            "audio/pcm" | "pcm16" => {
                let rate = value.get("rate").and_then(Value::as_u64).unwrap_or(24_000);
                Self::Pcm(
                    u32::try_from(rate)
                        .ok()
                        .filter(|&r| (8000..=192_000).contains(&r))
                        .ok_or(format!("unsupported rate {rate}"))?,
                )
            }
            "audio/pcmu" | "g711_ulaw" => Self::Mulaw,
            "audio/pcma" | "g711_alaw" => Self::Alaw,
            other => return Err(format!("unsupported audio format {other:?}")),
        })
    }
}

/// When an item ends by itself.
#[derive(Debug, Clone, PartialEq)]
enum TurnDetection {
    /// Only on `input_audio_buffer.commit`.
    Manual,
    /// After `silence` seconds without a token.
    Server {
        silence: f32,
        prefix: f32,
        raw: Value,
    },
    /// After `base` seconds without a token if the text ends a sentence, three times that
    /// otherwise.
    Semantic { base: f32, prefix: f32, raw: Value },
}

impl TurnDetection {
    fn parse(value: &Value) -> Result<Self, String> {
        if value.is_null() {
            return Ok(Self::Manual);
        }
        let seconds = |key: &str, default: u64| {
            #[allow(clippy::cast_precision_loss)]
            let ms = value.get(key).and_then(Value::as_u64).unwrap_or(default) as f32;
            ms / 1000.0
        };
        match value.get("type").and_then(Value::as_str) {
            Some("server_vad") | None => Ok(Self::Server {
                silence: seconds("silence_duration_ms", 500),
                prefix: seconds("prefix_padding_ms", 300),
                raw: value.clone(),
            }),
            Some("semantic_vad") => {
                let base = match value.get("eagerness").and_then(Value::as_str) {
                    Some("high") => 0.3,
                    Some("low") => 1.2,
                    Some("medium" | "auto") | None => 0.6,
                    Some(other) => return Err(format!("unknown eagerness {other:?}")),
                };
                Ok(Self::Semantic {
                    base,
                    prefix: 0.3,
                    raw: value.clone(),
                })
            }
            Some(other) => Err(format!("unknown turn detection {other:?}")),
        }
    }

    fn json(&self) -> Value {
        match self {
            Self::Manual => Value::Null,
            Self::Server { raw, .. } | Self::Semantic { raw, .. } => raw.clone(),
        }
    }

    /// Seconds of silence after `text` that end the turn; `None` without turn detection.
    fn silence_after(&self, text: &str) -> Option<f32> {
        match self {
            Self::Manual => None,
            Self::Server { silence, .. } => Some(*silence),
            Self::Semantic { base, .. } => {
                let ended = text.trim_end().ends_with(['.', '?', '!', '…']);
                Some(if ended { *base } else { 3.0 * base })
            }
        }
    }
}

/// The session's configuration.
struct Config {
    encoding: Encoding,
    model: String,
    language: Option<String>,
    delay: Option<String>,
    prompt: String,
    turn: TurnDetection,
}

/// The delay names and the streaming contexts they select.
fn stream_config(delay: Option<&str>, default: StreamConfig) -> Result<StreamConfig, String> {
    Ok(match delay {
        None => default,
        Some("minimal") => StreamConfig::MINIMAL,
        Some("low") => StreamConfig::LOW,
        Some("medium") => StreamConfig::MEDIUM,
        Some("high" | "xhigh") => StreamConfig::HIGH,
        Some(other) => return Err(format!("unknown delay {other:?}")),
    })
}

/// The utterance being received.
struct Item {
    id: String,
    /// Audio at the model's rate, from session sample `audio_start` on.
    audio: Vec<f32>,
    audio_start: usize,
    /// Whether `audio` lost samples to [`MAX_ITEM_SECONDS`].
    overflowed: bool,
    /// The item's stream, opened at its first audio, and the session sample it started at.
    live: Option<LiveStream>,
    stream_start: usize,
    /// The level of the audio streamed, from `stream_start` on.
    levels: Levels,
    tokens: Vec<TimedToken>,
    /// Whether `speech_started` was sent.
    speaking: bool,
    /// Whether the client was told that no stream was free; it's retried with more audio.
    refused: bool,
}

/// An event to send, before it gets its id.
type Pending = (&'static str, Value);

/// One client connection.
struct Session {
    engine: Engine,
    id: String,
    config: Config,
    events: u64,
    items: u64,
    resampler: StreamResampler,
    /// Samples at the model's rate received in this session.
    received: usize,
    item: Item,
    previous_item: Option<String>,
}

impl Session {
    fn new(engine: Engine) -> Result<Self> {
        let n = SESSIONS.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.subsec_nanos());
        let encoding = Encoding::Pcm(24_000);
        let config = Config {
            encoding,
            model: engine.settings().model_id.clone(),
            language: None,
            delay: None,
            prompt: String::new(),
            turn: TurnDetection::parse(&json!({
                "type": "server_vad",
                "threshold": 0.5,
                "prefix_padding_ms": 300,
                "silence_duration_ms": 500,
            }))
            .map_err(anyhow::Error::msg)?,
        };
        Ok(Self {
            resampler: StreamResampler::new(encoding.rate(), engine.sample_rate())?,
            item: Item::empty(String::new(), 0),
            engine,
            id: format!("sess_{nanos:08x}{n:04x}"),
            config,
            events: 0,
            items: 0,
            received: 0,
            previous_item: None,
        })
    }

    /// Starts a new item at session sample `start`, with the audio received from there on.
    fn next_item(&mut self, start: usize, audio: Vec<f32>) -> Item {
        self.items += 1;
        let id = format!(
            "item_{}_{:04}",
            self.id.trim_start_matches("sess_"),
            self.items
        );
        let mut item = Item::empty(id, start);
        item.audio = audio;
        std::mem::replace(&mut self.item, item)
    }

    fn event(&mut self, (kind, mut body): Pending) -> Message {
        self.events += 1;
        if let Value::Object(map) = &mut body {
            map.insert("type".into(), kind.into());
            let id = format!(
                "event_{}_{}",
                self.id.trim_start_matches("sess_"),
                self.events
            );
            map.insert("event_id".into(), id.into());
        }
        Message::Text(body.to_string().into())
    }

    fn events(&mut self, pending: Vec<Pending>) -> Vec<Message> {
        pending.into_iter().map(|p| self.event(p)).collect()
    }

    fn error(
        &mut self,
        code: &str,
        message: &str,
        param: Option<&str>,
        client_event: Option<&str>,
    ) -> Message {
        self.event((
            "error",
            json!({ "error": {
                "type": "invalid_request_error",
                "code": code,
                "message": message,
                "param": param,
                "event_id": client_event,
            }}),
        ))
    }

    fn language(&self) -> String {
        self.config
            .language
            .clone()
            .unwrap_or_else(|| self.engine.settings().default_language.clone())
    }

    /// The GA session object.
    fn session_json(&self) -> Value {
        json!({
            "type": "transcription",
            "object": "realtime.transcription_session",
            "id": self.id,
            "audio": { "input": {
                "format": self.config.encoding.format(),
                "transcription": {
                    "model": self.config.model,
                    "language": self.config.language,
                    "prompt": self.config.prompt,
                    "delay": self.config.delay,
                },
                "turn_detection": self.config.turn.json(),
                "noise_reduction": Value::Null,
            }},
            "include": [],
        })
    }

    /// The beta session object.
    fn beta_session_json(&self) -> Value {
        json!({
            "object": "realtime.transcription_session",
            "id": self.id,
            "input_audio_format": self.config.encoding.name(),
            "input_audio_transcription": {
                "model": self.config.model,
                "language": self.config.language,
                "prompt": self.config.prompt,
            },
            "turn_detection": self.config.turn.json(),
            "input_audio_noise_reduction": Value::Null,
            "include": [],
        })
    }

    /// Reads in a task of its own, which answers pings while the session computes, and
    /// handles the messages in order.
    async fn run(&mut self, socket: WebSocket) -> Result<()> {
        let (mut sink, mut source) = socket.split();
        let (queue, mut queued) = tokio::sync::mpsc::channel(MAX_QUEUED);
        let reader = tokio::spawn(async move {
            while let Some(Ok(message)) = source.next().await {
                match message {
                    Message::Text(text) => {
                        if queue.send(text).await.is_err() {
                            break;
                        }
                    }
                    Message::Close(_) => break,
                    _ => {}
                }
            }
        });
        self.next_item(0, Vec::new());
        let created = self.event(("session.created", json!({ "session": self.session_json() })));
        let mut result = sink.send(created).await;
        while result.is_ok()
            && let Some(text) = queued.recv().await
        {
            for reply in self.handle(text.as_str()).await {
                result = sink.send(reply).await;
                if result.is_err() {
                    break;
                }
            }
        }
        reader.abort();
        Ok(result?)
    }

    async fn handle(&mut self, text: &str) -> Vec<Message> {
        let Ok(event) = serde_json::from_str::<Value>(text) else {
            return vec![self.error("invalid_json", "the message isn't JSON", None, None)];
        };
        let client_event = event.get("event_id").and_then(Value::as_str);
        let kind = event
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        match kind {
            "session.update" | "transcription_session.update" => {
                let session = event.get("session").cloned().unwrap_or_default();
                let beta = kind == "transcription_session.update";
                match self.update(&session, beta) {
                    Ok(()) if beta => {
                        let body = json!({ "session": self.beta_session_json() });
                        vec![self.event(("transcription_session.updated", body))]
                    }
                    Ok(()) => {
                        let body = json!({ "session": self.session_json() });
                        vec![self.event(("session.updated", body))]
                    }
                    Err((param, message)) => {
                        vec![self.error("invalid_value", &message, Some(param), client_event)]
                    }
                }
            }
            "input_audio_buffer.append" => {
                let audio = event.get("audio").and_then(Value::as_str);
                let Some(bytes) = audio.and_then(|a| BASE64_STANDARD.decode(a).ok()) else {
                    let message = "audio must be base64";
                    return vec![self.error("invalid_value", message, Some("audio"), client_event)];
                };
                let samples = self.config.encoding.decode(&bytes);
                match self.resampler.push(&samples) {
                    Ok(samples) => self.take(&samples).await,
                    Err(e) => {
                        vec![self.error(
                            "invalid_value",
                            &e.to_string(),
                            Some("audio"),
                            client_event,
                        )]
                    }
                }
            }
            "input_audio_buffer.commit" => self.commit(client_event).await,
            "input_audio_buffer.clear" => {
                self.restart_audio();
                self.next_item(self.received, Vec::new());
                vec![self.event(("input_audio_buffer.cleared", json!({})))]
            }
            other => {
                let message = format!("{other:?} isn't supported in a transcription session");
                vec![self.error("unsupported_event", &message, Some("type"), client_event)]
            }
        }
    }

    /// Applies a session update, GA or beta shape. Errors name the parameter.
    fn update(&mut self, session: &Value, beta: bool) -> Result<(), (&'static str, String)> {
        if let Some(kind) = session.get("type").and_then(Value::as_str)
            && kind != "transcription"
        {
            return Err((
                "session.type",
                format!("only transcription sessions are supported, not {kind:?}"),
            ));
        }
        let (format, transcription, turn) = if beta {
            (
                session.get("input_audio_format"),
                session.get("input_audio_transcription"),
                session.get("turn_detection"),
            )
        } else {
            let input = session.pointer("/audio/input");
            (
                input.and_then(|i| i.get("format")),
                input.and_then(|i| i.get("transcription")),
                input.and_then(|i| i.get("turn_detection")),
            )
        };
        let encoding = format
            .map(Encoding::parse)
            .transpose()
            .map_err(|e| ("session.audio.input.format", e))?;
        let turn = turn
            .map(TurnDetection::parse)
            .transpose()
            .map_err(|e| ("session.audio.input.turn_detection", e))?;
        let mut language = self.config.language.clone();
        let mut delay = self.config.delay.clone();
        if let Some(t) = transcription {
            if let Some(l) = t.get("language") {
                language = l.as_str().filter(|l| !l.is_empty()).map(str::to_owned);
            } else if let Some(list) = t.get("languages").and_then(Value::as_array) {
                language = match list.as_slice() {
                    [one] => one.as_str().map(str::to_owned),
                    _ => None,
                };
            }
            if let Some(l) = &language
                && !self.engine.knows_language(l)
            {
                return Err((
                    "session.audio.input.transcription.language",
                    format!("unsupported language {l:?}"),
                ));
            }
            if let Some(d) = t.get("delay") {
                delay = d.as_str().map(str::to_owned);
                stream_config(delay.as_deref(), self.engine.settings().stream)
                    .map_err(|e| ("session.audio.input.transcription.delay", e))?;
            }
            if let Some(model) = t.get("model").and_then(Value::as_str) {
                model.clone_into(&mut self.config.model);
            }
            if let Some(prompt) = t.get("prompt").and_then(Value::as_str) {
                prompt.clone_into(&mut self.config.prompt);
            }
        }
        if let Some(encoding) = encoding
            && encoding != self.config.encoding
        {
            self.resampler = StreamResampler::new(encoding.rate(), self.engine.sample_rate())
                .map_err(|e| ("session.audio.input.format", e.to_string()))?;
            self.config.encoding = encoding;
        }
        if let Some(turn) = turn {
            self.config.turn = turn;
        }
        self.config.language = language;
        self.config.delay = delay;
        // An item without audio streams with the new settings; one with audio keeps its own.
        if self.item.audio.is_empty() && !self.item.overflowed {
            self.item.live = None;
        }
        Ok(())
    }

    /// Takes audio at the model's rate.
    async fn take(&mut self, samples: &[f32]) -> Vec<Message> {
        self.received += samples.len();
        self.item.keep(samples, self.engine.sample_rate());
        if let Some(live) = self.item.live.as_mut() {
            live.push(samples);
            self.item.levels.push(samples);
        }
        self.process().await
    }

    /// Streams the item: opens its stream with the audio kept so far, sends deltas, and on
    /// enough silence ends it and goes on with the next.
    async fn process(&mut self) -> Vec<Message> {
        let rate = self.engine.sample_rate();
        let mut out = Vec::new();
        loop {
            if self.item.live.is_none() {
                if self.item.audio.is_empty() {
                    return out;
                }
                let opened =
                    stream_config(self.config.delay.as_deref(), self.engine.settings().stream)
                        .map_err(anyhow::Error::msg)
                        .and_then(|config| self.engine.open_stream(config, &self.language()));
                match opened {
                    Ok(mut live) => {
                        live.push(&self.item.audio);
                        self.item.stream_start = self.item.audio_start;
                        self.item.levels = Levels::new(rate);
                        self.item.levels.push(&self.item.audio);
                        self.item.live = Some(live);
                    }
                    Err(e) => {
                        if !self.item.refused {
                            self.item.refused = true;
                            out.push(self.error("server_busy", &format!("{e:#}"), None, None));
                        }
                        return out;
                    }
                }
            }
            let Some(live) = self.item.live.as_mut() else {
                return out;
            };
            let tokens = match live.advance().await {
                Ok(tokens) => tokens,
                Err(e) => {
                    tracing::warn!(error = format!("{e:#}"), "streaming failed");
                    self.item.live = None;
                    out.push(self.error("server_error", "streaming failed", None, None));
                    return out;
                }
            };
            let pending = deliver(&mut self.item, tokens, &self.config.turn, rate);
            out.extend(self.events(pending));
            let Some(end) = self.turn_ended() else {
                if !self.item.speaking && self.config.turn != TurnDetection::Manual {
                    self.item.forget_before_speech(rate, self.received);
                }
                return out;
            };
            out.extend(self.end_turn(end).await);
        }
    }

    /// With turn detection, whether the turn ended: the last seconds of decoded audio hold no
    /// token and are quiet, or no token came for long. Returns where speech stopped and where
    /// to cut, in stream seconds.
    fn turn_ended(&self) -> Option<(f32, f32)> {
        let first = self.item.tokens.first()?;
        let last = self.item.tokens.last()?;
        let stream = self.item.live.as_ref()?.stream()?;
        let silence = self.config.turn.silence_after(&self.item.text())?;
        let decoded = stream.decoded_seconds();
        let quiet_from = decoded - silence;
        if last.time >= quiet_from {
            return None;
        }
        let speech = self.item.levels.loudest(first.time - 0.5, quiet_from);
        let threshold = (speech * QUIET_RATIO).max(QUIET_FLOOR);
        let quiet = self.item.levels.loudest(quiet_from, decoded) < threshold;
        (quiet || decoded - last.time >= silence + NOISY_EXTRA_SECONDS)
            .then_some((quiet_from, decoded - silence / 2.0))
    }

    /// Ends the item: speech stopped at `stopped` and the item ends at `end` (stream
    /// seconds); the audio after it starts the next.
    async fn end_turn(&mut self, (stopped, end): (f32, f32)) -> Vec<Message> {
        let rate = self.engine.sample_rate();
        let cut = self.item.stream_start + seconds_to_samples(end, rate);
        let stopped = self.item.session_seconds(stopped, rate);
        let body = json!({ "audio_end_ms": milliseconds(stopped), "item_id": self.item.id });
        let mut out = vec![self.event(("input_audio_buffer.speech_stopped", body))];
        let rest = self.item.split_off(cut);
        let mut item = self.next_item(cut, rest);
        out.extend(self.complete(&mut item, cut, false).await);
        out
    }

    /// `input_audio_buffer.commit`: ends the item with all audio so far.
    async fn commit(&mut self, client_event: Option<&str>) -> Vec<Message> {
        let rest = match self.resampler.flush() {
            Ok(rest) => rest,
            Err(e) => return vec![self.error("server_error", &e.to_string(), None, client_event)],
        };
        let mut out = self.take(&rest).await;
        self.restart_audio();
        let rate = self.engine.sample_rate();
        #[allow(clippy::cast_precision_loss)]
        let have = self.received.saturating_sub(self.item.audio_start) as f32 / rate as f32;
        if have < MIN_COMMIT_SECONDS {
            let message =
                format!("buffer too small: {have:.3} s of audio, at least {MIN_COMMIT_SECONDS} s");
            out.push(self.error(
                "input_audio_buffer_commit_empty",
                &message,
                None,
                client_event,
            ));
            return out;
        }
        let end = self.received;
        let mut item = self.next_item(end, Vec::new());
        out.extend(self.complete(&mut item, end, true).await);
        out
    }

    /// A new resampler, after a flush or clear.
    fn restart_audio(&mut self) {
        if let Ok(resampler) =
            StreamResampler::new(self.config.encoding.rate(), self.engine.sample_rate())
        {
            self.resampler = resampler;
        }
    }

    /// `committed`, the deltas of a manual commit's last chunk, and `completed`, for an item
    /// that ended at session sample `end`.
    async fn complete(&mut self, item: &mut Item, end: usize, manual: bool) -> Vec<Message> {
        let rate = self.engine.sample_rate();
        let body = json!({ "item_id": item.id, "previous_item_id": self.previous_item });
        let mut out = vec![self.event(("input_audio_buffer.committed", body))];
        self.previous_item = Some(item.id.clone());
        #[allow(clippy::cast_precision_loss)]
        let duration = end.saturating_sub(item.audio_start) as f32 / rate as f32;
        let offline = self.engine.settings().final_pass == FinalPass::Offline && !item.overflowed;
        if manual
            && !offline
            && let Some(live) = item.live.as_mut()
        {
            match live.finish().await {
                Ok(tokens) => {
                    let pending = deliver(item, tokens, &self.config.turn, rate);
                    out.extend(self.events(pending));
                }
                Err(e) => tracing::warn!(error = format!("{e:#}"), "streaming failed"),
            }
        }
        item.live = None;
        let transcript = if offline {
            let audio = std::mem::take(&mut item.audio);
            self.engine
                .transcribe(audio, self.language())
                .await
                .map(|t| t.text)
        } else {
            Ok(item.text())
        };
        let pending = match transcript {
            Ok(transcript) => (
                "conversation.item.input_audio_transcription.completed",
                json!({
                    "item_id": item.id,
                    "content_index": 0,
                    "transcript": transcript,
                    "usage": { "type": "duration", "seconds": seconds(duration) },
                }),
            ),
            Err(e) => {
                tracing::warn!(error = format!("{e:#}"), "transcription failed");
                (
                    "conversation.item.input_audio_transcription.failed",
                    json!({
                        "item_id": item.id,
                        "content_index": 0,
                        "error": {
                            "type": "server_error",
                            "code": "transcription_failed",
                            "message": "transcription failed",
                            "param": Value::Null,
                        },
                    }),
                )
            }
        };
        out.push(self.event(pending));
        out
    }
}

/// `speech_started` at an item's first token (with turn detection), then a delta per token.
fn deliver(
    item: &mut Item,
    tokens: Vec<TimedToken>,
    turn: &TurnDetection,
    rate: u32,
) -> Vec<Pending> {
    let mut out = Vec::new();
    for token in tokens {
        if !item.speaking {
            item.speaking = true;
            if let TurnDetection::Server { prefix, .. } | TurnDetection::Semantic { prefix, .. } =
                turn
            {
                let start = item.session_seconds(token.time, rate) - prefix;
                item.keep_from(start - BEFORE_SPEECH_SECONDS, rate);
                out.push((
                    "input_audio_buffer.speech_started",
                    json!({ "audio_start_ms": milliseconds(start), "item_id": item.id }),
                ));
            }
        }
        let delta = if item.tokens.is_empty() {
            token.text.trim_start().to_owned()
        } else {
            token.text.clone()
        };
        item.tokens.push(token);
        if !delta.is_empty() {
            out.push((
                "conversation.item.input_audio_transcription.delta",
                json!({ "item_id": item.id, "content_index": 0, "delta": delta }),
            ));
        }
    }
    out
}

impl Item {
    fn empty(id: String, start: usize) -> Self {
        Self {
            id,
            audio: Vec::new(),
            audio_start: start,
            overflowed: false,
            live: None,
            stream_start: start,
            levels: Levels::new(16_000),
            tokens: Vec::new(),
            speaking: false,
            refused: false,
        }
    }

    fn text(&self) -> String {
        let text: String = self.tokens.iter().map(|t| t.text.as_str()).collect();
        text.trim().to_owned()
    }

    /// Session seconds of a time in this item's stream.
    fn session_seconds(&self, stream_seconds: f32, rate: u32) -> f32 {
        #[allow(clippy::cast_precision_loss)]
        let start = self.stream_start as f32 / rate as f32;
        start + stream_seconds
    }

    /// Keeps audio for the final pass, up to [`MAX_ITEM_SECONDS`].
    fn keep(&mut self, samples: &[f32], rate: u32) {
        if self.overflowed {
            return;
        }
        if self.audio.len() + samples.len() > seconds_to_samples(MAX_ITEM_SECONDS, rate) {
            self.overflowed = true;
            self.audio = Vec::new();
            return;
        }
        self.audio.extend_from_slice(samples);
    }

    /// Drops kept audio before session second `start`.
    fn keep_from(&mut self, start: f32, rate: u32) {
        let first = seconds_to_samples(start.max(0.0), rate);
        let drop = first.saturating_sub(self.audio_start).min(self.audio.len());
        self.audio.drain(..drop);
        self.audio_start += drop;
    }

    /// Before speech, keeps only the last seconds that may hold its start.
    fn forget_before_speech(&mut self, rate: u32, received: usize) {
        #[allow(clippy::cast_precision_loss)]
        let now = received as f32 / rate as f32;
        self.keep_from(now - 2.0 * BEFORE_SPEECH_SECONDS, rate);
    }

    /// Splits off the kept audio from session sample `cut` on.
    fn split_off(&mut self, cut: usize) -> Vec<f32> {
        let at = cut.saturating_sub(self.audio_start).min(self.audio.len());
        self.audio.split_off(at)
    }
}

/// The RMS level of the audio, per [`LEVEL_SECONDS`].
struct Levels {
    frame: usize,
    rms: Vec<f32>,
    sum: f32,
    count: usize,
}

impl Levels {
    fn new(rate: u32) -> Self {
        Self {
            frame: seconds_to_samples(LEVEL_SECONDS, rate).max(1),
            rms: Vec::new(),
            sum: 0.0,
            count: 0,
        }
    }

    fn push(&mut self, samples: &[f32]) {
        for &s in samples {
            self.sum += s * s;
            self.count += 1;
            if self.count == self.frame {
                #[allow(clippy::cast_precision_loss)]
                self.rms.push((self.sum / self.count as f32).sqrt());
                (self.sum, self.count) = (0.0, 0);
            }
        }
    }

    /// The loudest 100 ms (five frames averaged, so a click doesn't count) from `from` to
    /// `to` seconds.
    fn loudest(&self, from: f32, to: f32) -> f32 {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let index = |t: f32| ((t.max(0.0) / LEVEL_SECONDS) as usize).min(self.rms.len());
        let frames = self.rms.get(index(from)..index(to)).unwrap_or_default();
        if frames.len() < 5 {
            return frames.iter().copied().fold(0.0, f32::max);
        }
        frames
            .windows(5)
            .map(|w| w.iter().sum::<f32>() / 5.0)
            .fold(0.0, f32::max)
    }
}

fn seconds_to_samples(seconds: f32, rate: u32) -> usize {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    let samples = (seconds.max(0.0) * rate as f32).round() as usize;
    samples
}

fn milliseconds(seconds: f32) -> u64 {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let ms = (seconds.max(0.0) * 1000.0).round() as u64;
    ms
}

/// Seconds for JSON, rounded to milliseconds.
fn seconds(value: f32) -> f64 {
    (f64::from(value) * 1000.0).round() / 1000.0
}
