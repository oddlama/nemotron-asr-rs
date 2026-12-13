//! `OpenAI`'s speech-to-text API: `POST /v1/audio/transcriptions` (also as server-sent events
//! with `stream=true`), `GET /v1/realtime` (see [`crate::realtime`]) and `GET /v1/models`.

use std::fmt::Write as _;

use axum::extract::{DefaultBodyLimit, Multipart, State};
use axum::http::{StatusCode, header};
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use nemotron_asr::{Segment, TimedToken, Transcript};
use serde_json::{Value, json};

use crate::engine::Engine;
use crate::languages;

/// Longest a subtitle segment gets before it's split at a word.
const SEGMENT_SECONDS: f32 = 7.0;

/// The HTTP routes, with uploads up to `max_upload_bytes`.
pub fn router(engine: Engine, max_upload_bytes: usize) -> Router {
    Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/v1/models", get(models))
        .route("/v1/audio/transcriptions", post(transcriptions))
        .route("/v1/realtime", get(crate::realtime::upgrade))
        .layer(DefaultBodyLimit::max(max_upload_bytes))
        .with_state(engine)
}

/// An error in `OpenAI`'s shape: `{"error": {"message", "type", "param", "code"}}`.
pub struct ApiError {
    status: StatusCode,
    message: String,
    param: Option<&'static str>,
}

impl ApiError {
    fn invalid(param: &'static str, message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
            param: Some(param),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let kind = if self.status.is_client_error() {
            "invalid_request_error"
        } else {
            "server_error"
        };
        let body = json!({ "error": {
            "message": self.message,
            "type": kind,
            "param": self.param,
            "code": Value::Null,
        }});
        (self.status, Json(body)).into_response()
    }
}

async fn models(State(engine): State<Engine>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{ "id": engine.settings().model_id, "object": "model", "created": 0, "owned_by": "nvidia" }],
    }))
}

/// The response formats of `/v1/audio/transcriptions`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Format {
    Json,
    Text,
    Srt,
    Vtt,
    VerboseJson,
}

/// A parsed transcription request.
struct Request {
    file: Vec<u8>,
    file_name: Option<String>,
    model: Option<String>,
    language: Option<String>,
    format: Format,
    words: bool,
    stream: bool,
}

async fn parse(mut multipart: Multipart) -> Result<Request, ApiError> {
    let mut request = Request {
        file: Vec::new(),
        file_name: None,
        model: None,
        language: None,
        format: Format::Json,
        words: false,
        stream: false,
    };
    let mut has_file = false;
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| ApiError::invalid("file", format!("reading the upload: {e}")))?
    {
        let name = field.name().unwrap_or_default().to_owned();
        if name == "file" {
            request.file_name = field.file_name().map(str::to_owned);
            request.file = field
                .bytes()
                .await
                .map_err(|e| ApiError::invalid("file", format!("reading the file: {e}")))?
                .to_vec();
            has_file = true;
            continue;
        }
        let value = field
            .text()
            .await
            .map_err(|e| ApiError::invalid("file", format!("reading {name}: {e}")))?;
        match name.as_str() {
            "model" => request.model = Some(value),
            "language" if !value.is_empty() => request.language = Some(value),
            "response_format" => {
                request.format = match value.as_str() {
                    "json" => Format::Json,
                    "text" => Format::Text,
                    "srt" => Format::Srt,
                    "vtt" => Format::Vtt,
                    "verbose_json" => Format::VerboseJson,
                    other => {
                        return Err(ApiError::invalid(
                            "response_format",
                            format!("unsupported format {other:?}"),
                        ));
                    }
                };
            }
            "timestamp_granularities[]" | "timestamp_granularities" => {
                request.words |= value == "word";
            }
            "stream" => request.stream = matches!(value.as_str(), "true" | "True" | "1"),
            // Accepted and ignored, like other non-Whisper backends: prompt, temperature, ...
            _ => {}
        }
    }
    if !has_file {
        return Err(ApiError::invalid("file", "no file was uploaded"));
    }
    Ok(request)
}

async fn transcriptions(
    State(engine): State<Engine>,
    multipart: Multipart,
) -> Result<Response, ApiError> {
    let request = parse(multipart).await?;
    if let Some(model) = &request.model
        && model != &engine.settings().model_id
    {
        tracing::debug!(
            requested = model,
            served = engine.settings().model_id,
            "serving another model id"
        );
    }
    let language = request
        .language
        .clone()
        .unwrap_or_else(|| engine.settings().default_language.clone());
    if !engine.knows_language(&language) {
        return Err(ApiError::invalid(
            "language",
            format!("unsupported language {language:?}"),
        ));
    }
    let extension = request
        .file_name
        .as_deref()
        .and_then(|n| n.rsplit_once('.'))
        .map(|(_, e)| e.to_ascii_lowercase());
    let rate = engine.sample_rate();
    let samples = tokio::task::spawn_blocking(move || {
        nemotron_asr::audio::decode(request.file, extension.as_deref(), rate)
    })
    .await
    .map_err(|e| server_error(&e))?
    .map_err(|e| ApiError::invalid("file", e.to_string()))?;
    if request.stream {
        return Ok(stream_events(engine, samples, language));
    }
    let transcript = engine
        .transcribe(samples, language.clone())
        .await
        .map_err(|e| {
            tracing::warn!(error = format!("{e:#}"), "transcription failed");
            server_error(&e)
        })?;
    Ok(render(
        &transcript,
        request.format,
        request.words,
        &language,
    ))
}

/// `stream=true`: a `transcript.text.delta` per transcribed segment as server-sent events,
/// then `transcript.text.done` with the whole text.
fn stream_events(engine: Engine, samples: Vec<f32>, language: String) -> Response {
    let (events, received) = tokio::sync::mpsc::unbounded_channel::<Value>();
    let duration = engine.duration(&samples);
    tokio::spawn(async move {
        let mut text = String::new();
        let done = engine
            .transcribe_segments(samples, language, |tokens| {
                let piece: String = tokens.iter().map(|t| t.text.as_str()).collect();
                let delta = if text.is_empty() {
                    piece.trim_start().to_owned()
                } else {
                    piece
                };
                if !delta.is_empty() {
                    text.push_str(&delta);
                    let _ = events.send(json!({ "type": "transcript.text.delta", "delta": delta }));
                }
            })
            .await;
        let last = match done {
            Ok(_) => json!({
                "type": "transcript.text.done",
                "text": text.trim_end(),
                "usage": { "type": "duration", "seconds": seconds(duration) },
            }),
            Err(e) => {
                tracing::warn!(error = format!("{e:#}"), "transcription failed");
                json!({ "type": "error", "error": { "type": "server_error", "message": "transcription failed" } })
            }
        };
        let _ = events.send(last);
    });
    let stream = futures_util::stream::unfold(received, |mut received| async move {
        let event = received.recv().await?;
        Some((Event::default().data(event.to_string()), received))
    });
    Sse::new(futures_util::StreamExt::map(
        stream,
        Ok::<_, std::convert::Infallible>,
    ))
    .into_response()
}

/// Seconds for JSON, rounded to milliseconds: `f32` times would show as `10.649999618530273`.
fn seconds(value: f32) -> f64 {
    (f64::from(value) * 1000.0).round() / 1000.0
}

fn server_error(e: &dyn std::fmt::Display) -> ApiError {
    ApiError {
        status: StatusCode::INTERNAL_SERVER_ERROR,
        message: format!("transcription failed: {e}"),
        param: None,
    }
}

fn render(transcript: &Transcript, format: Format, words: bool, language: &str) -> Response {
    let text_response = |content_type: &'static str, body: String| {
        ([(header::CONTENT_TYPE, content_type)], body).into_response()
    };
    match format {
        Format::Json => Json(json!({ "text": transcript.text })).into_response(),
        Format::Text => text_response(
            "text/plain; charset=utf-8",
            format!("{}\n", transcript.text),
        ),
        Format::Srt => text_response(
            "application/x-subrip; charset=utf-8",
            srt(&transcript.segments(SEGMENT_SECONDS)),
        ),
        Format::Vtt => text_response(
            "text/vtt; charset=utf-8",
            vtt(&transcript.segments(SEGMENT_SECONDS)),
        ),
        Format::VerboseJson => Json(verbose_json(transcript, words, language)).into_response(),
    }
}

/// `seconds` as `HH:MM:SS` plus milliseconds after `separator`.
fn timestamp(seconds: f32, separator: char) -> String {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let ms = (seconds.max(0.0) * 1000.0).round() as u64;
    format!(
        "{:02}:{:02}:{:02}{separator}{:03}",
        ms / 3_600_000,
        ms / 60_000 % 60,
        ms / 1000 % 60,
        ms % 1000
    )
}

/// `SubRip` subtitles.
#[must_use]
pub fn srt(segments: &[Segment]) -> String {
    let mut out = String::new();
    for (i, s) in segments.iter().enumerate() {
        let _ = write!(
            out,
            "{}\n{} --> {}\n{}\n\n",
            i + 1,
            timestamp(s.start, ','),
            timestamp(s.end, ','),
            s.text
        );
    }
    out
}

/// `WebVTT` subtitles.
#[must_use]
pub fn vtt(segments: &[Segment]) -> String {
    let mut out = String::from("WEBVTT\n\n");
    for s in segments {
        let _ = write!(
            out,
            "{} --> {}\n{}\n\n",
            timestamp(s.start, '.'),
            timestamp(s.end, '.'),
            s.text
        );
    }
    out
}

/// Words with their times: a word starts at a token beginning with a space and ends where
/// the next one starts.
#[must_use]
pub fn words(tokens: &[TimedToken], duration: f32) -> Vec<(String, f32, f32)> {
    let mut words: Vec<(String, f32, f32)> = Vec::new();
    for token in tokens {
        match words.last_mut() {
            Some(last) if !token.text.starts_with(' ') => last.0.push_str(&token.text),
            _ => {
                if let Some(last) = words.last_mut() {
                    last.2 = token.time;
                }
                words.push((token.text.trim_start().to_owned(), token.time, duration));
            }
        }
    }
    words
}

fn verbose_json(transcript: &Transcript, with_words: bool, language: &str) -> Value {
    let segments: Vec<Value> = transcript
        .segments(SEGMENT_SECONDS)
        .iter()
        .enumerate()
        .map(|(i, s)| {
            json!({
                "id": i,
                "seek": 0,
                "start": seconds(s.start),
                "end": seconds(s.end),
                "text": s.text,
                "tokens": [],
                "temperature": 0.0,
                "avg_logprob": 0.0,
                "compression_ratio": 0.0,
                "no_speech_prob": 0.0,
            })
        })
        .collect();
    let mut body = json!({
        "task": "transcribe",
        "language": languages::name(language).unwrap_or(language),
        "duration": seconds(transcript.duration),
        "text": transcript.text,
        "segments": segments,
    });
    if with_words {
        let words: Vec<Value> = words(&transcript.tokens, transcript.duration)
            .into_iter()
            .map(|(word, start, end)| json!({ "word": word, "start": seconds(start), "end": seconds(end) }))
            .collect();
        if let Some(object) = body.as_object_mut() {
            object.insert("words".to_owned(), Value::Array(words));
        }
    }
    body
}
