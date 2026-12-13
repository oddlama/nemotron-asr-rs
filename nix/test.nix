# The module end to end on the CPU, with the real model: the OpenAI API with an Opus upload,
# streamed as server-sent events, the Realtime API with manual commits and with turn detection,
# and Wyoming as Home Assistant uses it, streaming. The CPU takes seconds per step, so streams
# run at the highest latency (the fewest steps).
{ pkgs, nixosModule }:
pkgs.testers.runNixOSTest {
  name = "nemotron-asr";

  nodes.machine =
    { pkgs, ... }:
    {
      imports = [ nixosModule ];
      services.nemotron-asr = {
        enable = true;
        language = "de";
        wyoming.enable = true;
        streaming.latency = "high";
      };
      virtualisation = {
        memorySize = 6144;
        cores = 4;
      };
      environment.systemPackages = [
        pkgs.curl
        pkgs.ffmpeg-headless
        pkgs.jq
        (pkgs.python3.withPackages (p: [ p.websockets ]))
      ];
    };

  testScript = ''
    import json

    audio = "${../tests/data/de-mls-3.opus}"
    api = "http://127.0.0.1:8090/v1/audio/transcriptions"

    machine.wait_for_unit("nemotron-asr.service")
    machine.wait_for_open_port(8090)
    machine.wait_for_open_port(10300)

    with subtest("the OpenAI API transcribes an Opus upload"):
        text = machine.succeed(f"curl -sf -F file=@{audio} -F response_format=text {api}")
        assert "Freut mich, freut mich" in text and "Diensten" in text, text

    with subtest("verbose_json has segments and word times"):
        body = json.loads(machine.succeed(
            f"curl -sf -F file=@{audio} -F response_format=verbose_json -F 'timestamp_granularities[]=word' {api}"
        ))
        assert body["language"] == "german" and len(body["segments"]) == 2, body
        assert body["words"][0]["word"] == "Freut" and body["words"][0]["start"] > 0.5, body["words"][0]

    with subtest("an unknown language is refused with OpenAI's error format"):
        error = json.loads(machine.succeed(f"curl -s -F file=@{audio} -F language=xx {api}"))
        assert error["error"]["param"] == "language", error

    with subtest("stream=true sends deltas, then the whole text"):
        events = [
            json.loads(line.removeprefix("data: "))
            for line in machine.succeed(f"curl -sfN -F file=@{audio} -F stream=true {api}").splitlines()
            if line.startswith("data: ")
        ]
        assert [e["type"] for e in events] == ["transcript.text.delta", "transcript.text.done"], events
        assert "Diensten" in events[-1]["text"] and events[-1]["usage"]["seconds"] > 10, events

    with subtest("Wyoming describes the model and streams the transcript"):
        machine.succeed(f"ffmpeg -nostdin -loglevel error -i {audio} -ac 1 -ar 16000 -c:a pcm_s16le /tmp/audio.wav")
        result = json.loads(machine.succeed(
            "python3 ${../tests/wyoming-client.py} 127.0.0.1 10300 /tmp/audio.wav de"
        ))
        assert len(result["languages"]) == 25 and "de" in result["languages"], result
        assert result["streaming"], result
        events = result["events"]
        assert events[0] == "transcript-start" and events[-2:] == ["transcript", "transcript-stop"], events
        chunks = result["chunks"]
        assert len(chunks) > 1 and all(a in b for a, b in zip(chunks, chunks[1:])), chunks
        assert chunks[0].startswith("Freut") and "Freut mich" in result["text"], result

    realtime = "python3 ${../tests/realtime-client.py} 'ws://127.0.0.1:8090/v1/realtime?model=nemotron'"
    machine.succeed(f"ffmpeg -nostdin -loglevel error -i {audio} -ac 1 -ar 24000 -f s16le /tmp/audio.raw")

    with subtest("the Realtime API streams deltas and completes a committed item"):
        result = json.loads(machine.succeed(f"{realtime} /tmp/audio.raw de manual"))
        [(item, completed)] = result["completed"].items()
        assert result["deltas"][item].startswith("Freut mich, freut mich"), result
        assert "Lords Diensten" in completed["transcript"] and completed["seconds"] > 10, result

    with subtest("Realtime turn detection splits two utterances at the pause"):
        machine.succeed(
            "python3 -c 'import sys; a = open(\"/tmp/audio.raw\", \"rb\").read(); "
            "open(\"/tmp/two.raw\", \"wb\").write(a + bytes(24000 * 3) + a)'"
        )
        result = json.loads(machine.succeed(f"{realtime} /tmp/two.raw de vad - 2"))
        assert result["events"].count("input_audio_buffer.speech_started") == 2, result
        transcripts = [c["transcript"] for c in result["completed"].values()]
        assert len(transcripts) == 2 and all(t.startswith("Freut mich") and "Diensten" in t for t in transcripts), result
  '';
}
