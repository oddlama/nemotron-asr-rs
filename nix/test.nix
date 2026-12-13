# The module end to end on the CPU, with the real model: the OpenAI API with an Opus upload,
# and Wyoming as Home Assistant uses it.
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
      };
      virtualisation = {
        memorySize = 6144;
        cores = 4;
      };
      environment.systemPackages = [
        pkgs.curl
        pkgs.ffmpeg-headless
        pkgs.jq
        pkgs.python3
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

    with subtest("Wyoming describes the model and transcribes PCM"):
        machine.succeed(f"ffmpeg -nostdin -loglevel error -i {audio} -ac 1 -ar 16000 -c:a pcm_s16le /tmp/audio.wav")
        result = json.loads(machine.succeed(
            "python3 ${../tests/wyoming-client.py} 127.0.0.1 10300 /tmp/audio.wav de"
        ))
        assert len(result["languages"]) == 25 and "de" in result["languages"], result
        assert "Freut mich" in result["text"], result
  '';
}
