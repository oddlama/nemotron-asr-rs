# nemotron-asr-rs

Inference for NVIDIA's [Nemotron-Labs-Unified-ASR-0.6b] in Rust with [candle]: multilingual
speech recognition with punctuation and capitalization for 25 European languages, on a GPU
(CUDA) or the CPU. It comes with an OpenAI-compatible server and a Wyoming server for Home
Assistant.

The model is a FastConformer encoder with a language-ID prompt and an RNN-T decoder. This
crate reimplements it from NeMo's source, without Python:

- the log-mel frontend, with the checkpoint's own window and filterbank,
- `dw_striding` subsampling, Conformer layers with Transformer-XL relative positional
  attention,
- the language prompt, and greedy RNN-T decoding with token timestamps.

It decodes the same tokens as NeMo, in `f32` and `f16`. Every layer stays within 2.7e-5
(`f32`) and 8e-3 (`f16`) of NeMo's outputs on LibriSpeech and German MLS samples
([`tests/reference.rs`](crates/nemotron-asr/tests/reference.rs)).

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
  and words with `timestamp_granularities[]=word`).
- `GET /v1/models` and `GET /health`.
- Wyoming (`--wyoming`): `describe` lists the model and its languages; `transcribe`,
  `audio-start`, `audio-chunk` (16-bit PCM) and `audio-stop` give a `transcript`, as Home
  Assistant's Wyoming integration sends them.

Transcriptions run one at a time. Audio longer than `--max-segment` seconds (60) is split
at its quietest points and transcribed piece by piece: the encoder attends over a whole
pass, so its memory grows with the square of the length.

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

## License

The code is licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
The model is NVIDIA's, under the [OpenMDW License Agreement 1.1]. The test recording is
from Multilingual LibriSpeech, under CC BY 4.0 ([attribution](tests/data/README.md)).

[OpenMDW License Agreement 1.1]: https://github.com/OpenMDW/OpenMDW/blob/main/1.1/LICENSE.OpenMDW-1.1
