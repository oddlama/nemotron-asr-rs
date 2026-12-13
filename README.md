# nemotron-asr-rs

Inference for NVIDIA's [Nemotron-Labs-Unified-ASR-0.6b] in Rust with [candle]: multilingual
speech recognition with punctuation and capitalization for 25 European languages, on a GPU
(CUDA) or the CPU, offline or streaming. It comes with an OpenAI-compatible server (including
the Realtime API for live transcription) and a Wyoming server for Home Assistant.

The model is a FastConformer encoder with a language-ID prompt and an RNN-T decoder. This
crate reimplements it from NeMo's source, without Python:

- the log-mel frontend, with the checkpoint's own window and filterbank,
- `dw_striding` subsampling, Conformer layers with Transformer-XL relative positional
  attention,
- the language prompt, and greedy RNN-T decoding with token timestamps,
- streaming: NeMo's buffered streaming with the chunked attention the model was trained
  with, fed as audio arrives.

It decodes the same tokens as NeMo, in `f32` and `f16`. Every layer stays within 2.7e-5
(`f32`) and 8e-3 (`f16`) of NeMo's outputs on LibriSpeech and German MLS samples
([`tests/reference.rs`](crates/nemotron-asr/tests/reference.rs)). Streaming decodes the same
tokens at the same frames as NeMo's streaming at every latency the model card lists, however
the audio is split into pieces ([`tests/streaming.rs`](crates/nemotron-asr/tests/streaming.rs)).

### Streaming

Each step encodes a window of left context (5.6 s), chunk and right context, and decodes the
chunk; the right context is the look-ahead. A token is final `chunk + right` after it was
spoken, and doesn't change afterwards. The presets are the model card's:

| preset    | chunk, s | right, s | latency, s | German WER (model card) |
| --------- | -------- | -------- | ---------- | ----------------------- |
| `minimal` | 0.08     | 0.08     | 0.16       | 10.0 %                  |
| `low`     | 0.16     | 0.40     | 0.56       | 6.3 %                   |
| `medium`  | 0.56     | 0.56     | 1.12       | 5.5 %                   |
| `high`    | 1.04     | 1.04     | 2.08       | –                       |
| offline   | –        | –        | –          | 4.3 %                   |

Since offline transcription is clearly more accurate, the server streams partial text and by
default transcribes each finished utterance again offline for its final transcript
(`--final-pass`).

[Nemotron-Labs-Unified-ASR-0.6b]: https://huggingface.co/nvidia/nemotron-labs-unified-asr-0.6b
[candle]: https://github.com/huggingface/candle

## Usage

Convert NVIDIA's `.nemo` checkpoint once into a model directory (`config.json` and
`model.safetensors`, about 1.25 GB in `f16`):

```sh
nemotron-asr convert nemotron-labs-unified-asr-0.6b.nemo model/
```

Transcribe files. WAV, FLAC, MP3, AAC/M4A, Vorbis and Opus (Ogg, WebM) are decoded,
mixed down to mono and resampled:

```sh
nemotron-asr transcribe --model model/ --language de recording.ogg
nemotron-asr transcribe --model model/ --language de --stream low recording.ogg
```

`--language` takes one of the 25 ISO 639-1 codes (bg cs da de el en es et fi fr hr hu it
lt lv mt nl pl pt ro ru sk sl sv uk), or `auto` to let the model identify it. Naming it
is more accurate.

### Server

```sh
nemotron-asr-server --model model/ --listen 127.0.0.1:8090 --wyoming 127.0.0.1:10300
```

- `POST /v1/audio/transcriptions`, OpenAI's API: multipart `file`, optional `language`,
  `response_format` `json` (default), `text`, `srt`, `vtt` or `verbose_json` (segments,
  and words with `timestamp_granularities[]=word`). With `stream=true`, server-sent
  `transcript.text.delta` events per segment, then `transcript.text.done`.
- `GET /v1/realtime`, OpenAI's Realtime API as a transcription session (WebSocket):
  `session.update` (GA shape with `session.type = "transcription"`, or the beta
  `transcription_session.update`), `input_audio_buffer.append` (`audio/pcm` at 24 kHz or
  another rate, `audio/pcmu`, `audio/pcma`), `commit` and `clear`. It answers with a
  `conversation.item.input_audio_transcription.delta` per token as it's decoded and a
  `...completed` per item. `delay` (`minimal` … `xhigh`) picks the latency preset.
  `turn_detection: null` ends items on `commit` only. With `server_vad` (the default), the
  model is the voice activity detector. Speech starts with an item's first token. It ends
  when the last `silence_duration_ms` of decoded audio hold no token and are 20 dB below
  the speech. `semantic_vad` waits less after a sentence ends, by `eagerness`.
- `GET /v1/models` and `GET /health`.
- Wyoming (`--wyoming`): `describe` lists the model and its languages; `transcribe`,
  `audio-start`, `audio-chunk` (16-bit PCM) and `audio-stop` give a `transcript`, as Home
  Assistant's Wyoming integration sends them. It streams: `transcript-start` at
  `audio-start`, a `transcript-chunk` with the text so far as it grows, and
  `transcript-stop` after the `transcript`.

The device does one thing at a time: an offline segment or a stream's chunk, in turns, so a
long upload delays live streams by one segment at most. Audio longer than `--max-segment`
seconds (60) is split at its quietest points and transcribed piece by piece: the encoder
attends over a whole pass, so its memory grows with the square of the length.
`--stream-latency` (`low`) is the default latency, `--max-streams` (16) the most streams.

On a GPU the server reserves its memory at startup. candle allocates from CUDA's
stream-ordered memory pool, which would give unused memory back to the driver at every
synchronization. The server makes the pool keep it, then runs the largest computations once
(a full segment, a window of each preset) and logs the memory it holds. Requests never
allocate from the driver after that. Another process on the GPU can't take memory a request
would need, and the first request is as fast as any.

## Nix

```nix
{
  inputs.nemotron-asr-rs.url = "github:oddlama/nemotron-asr-rs";

  # in a NixOS configuration:
  imports = [ inputs.nemotron-asr-rs.nixosModules.default ];
  services.nemotron-asr = {
    enable = true;
    # CUDA build; set cudaCapability for the GPU (default "75", Turing).
    package = pkgs.nemotron-asr-cuda;
    language = "de";
    wyoming.enable = true;
    streaming.latency = "low";
  };
}
```

The module adds the overlay (`nemotron-asr`, `nemotron-asr-cuda`,
`nemotron-asr-model`). The default model downloads NVIDIA's checkpoint at a pinned
revision and converts it at build time. Other GPUs:
`pkgs.nemotron-asr.override { cudaSupport = true; cudaCapability = "86"; cudaPackages =
pkgs.cudaPackages_13_4; }`.

`nix flake check` builds the CPU and CUDA packages with their tests, runs clippy and
treefmt, and a NixOS VM test of the module with the real model.

## Development

`nix develop` has the toolchain. To compare against NeMo, record its reference with
[`scripts/nemo-reference.py`](scripts/nemo-reference.py) (needs NeMo 3.1), convert the
checkpoint with `--dtype f32` (and `f16`), then:

```sh
NEMOTRON_ASR_REFERENCE=ref/ NEMOTRON_ASR_MODEL_F32=model-f32/ NEMOTRON_ASR_MODEL_F16=model-f16/ \
  cargo test --release -p nemotron-asr --test reference -- --nocapture
```

For streaming, record NeMo's buffered streaming per context (in encoder frames, e.g.
`70 2 5` for `low`) with
[`scripts/nemo-streaming-reference.py`](scripts/nemo-streaming-reference.py) into its own
directory, then run the `streaming` test with `NEMOTRON_ASR_STREAM_REFERENCE` pointing there
(and `NEMOTRON_ASR_STREAM_FILTER` to pick references; on the CPU, `minimal` takes minutes).

## License

The code is licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
The model is NVIDIA's, under the [OpenMDW License Agreement 1.1]. The test recording is
from Multilingual LibriSpeech, under CC BY 4.0 ([attribution](tests/data/README.md)).

[OpenMDW License Agreement 1.1]: https://github.com/OpenMDW/OpenMDW/blob/main/1.1/LICENSE.OpenMDW-1.1
