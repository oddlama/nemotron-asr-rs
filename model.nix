# NVIDIA's checkpoint at a pinned revision, converted into a model directory for
# nemotron-asr (`config.json`, `model.safetensors`).
{
  lib,
  fetchurl,
  runCommand,
  nemotron-asr,
  dtype ? "f16",
}:
let
  revision = "023ce907267a09a308a5cb69239447cb3d0c1597";
  nemo = fetchurl {
    name = "nemotron-labs-unified-asr-0.6b.nemo";
    url = "https://huggingface.co/nvidia/nemotron-labs-unified-asr-0.6b/resolve/${revision}/nemotron-labs-unified-asr-0.6b.nemo";
    hash = "sha256-FxjMG0T7hZeyNWMo1wao2J8xw4nKbyJWwuP3Q8AkaTY=";
  };
in
runCommand "nemotron-labs-unified-asr-0.6b-${dtype}"
  {
    passthru = { inherit nemo revision dtype; };
    meta = {
      description = "Nemotron-Labs-Unified-ASR-0.6b, converted for nemotron-asr";
      homepage = "https://huggingface.co/nvidia/nemotron-labs-unified-asr-0.6b";
      license = {
        fullName = "OpenMDW License Agreement 1.1";
        url = "https://github.com/OpenMDW/OpenMDW/blob/main/1.1/LICENSE.OpenMDW-1.1";
        free = true;
        redistributable = true;
      };
    };
  }
  ''
    ${lib.getExe' nemotron-asr "nemotron-asr"} convert --dtype ${dtype} ${nemo} $out
  ''
