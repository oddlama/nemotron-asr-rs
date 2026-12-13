{
  config,
  lib,
  pkgs,
  ...
}:
let
  inherit (lib)
    literalExpression
    mkEnableOption
    mkIf
    mkOption
    mkPackageOption
    types
    ;

  cfg = config.services.nemotron-asr;
  cuda = cfg.device == "cuda";

  # host:port, with brackets around IPv6 addresses.
  socket =
    address: port:
    if lib.hasInfix ":" address then "[${address}]:${toString port}" else "${address}:${toString port}";

  args = [
    "--model"
    "${cfg.model}"
    "--listen"
    (socket cfg.address cfg.port)
    "--model-id"
    cfg.modelId
    "--language"
    cfg.language
    "--dtype"
    cfg.dtype
    "--max-segment"
    (toString cfg.maxSegmentSeconds)
    "--max-upload-mib"
    (toString cfg.maxUploadMiB)
    "--stream-latency"
    cfg.streaming.latency
    "--max-streams"
    (toString cfg.streaming.maxStreams)
    "--final-pass"
    cfg.streaming.finalPass
  ]
  ++ lib.optionals cfg.wyoming.enable [
    "--wyoming"
    (socket cfg.wyoming.address cfg.wyoming.port)
  ]
  ++ lib.optionals (!cuda) [ "--cpu" ]
  ++ cfg.extraArgs;
in
{
  options.services.nemotron-asr = {
    enable = mkEnableOption "the nemotron-asr speech-to-text server (OpenAI API, optionally Wyoming)";

    package = mkPackageOption pkgs "nemotron-asr" {
      example = "nemotron-asr-cuda";
      extraDescription = ''
        Use a build with `cudaSupport = true` (and the GPU's `cudaCapability`) for
        GPU inference; {option}`services.nemotron-asr.device` follows it.
      '';
    };

    model = mkOption {
      type = types.path;
      default = pkgs.nemotron-asr-model;
      defaultText = literalExpression "pkgs.nemotron-asr-model";
      description = ''
        The converted model directory (`config.json`, `model.safetensors`). The default
        downloads NVIDIA's checkpoint at a pinned revision and converts it at build time.
      '';
    };

    address = mkOption {
      type = types.str;
      default = "127.0.0.1";
      description = "Address of the OpenAI-compatible HTTP API.";
    };

    port = mkOption {
      type = types.port;
      default = 8090;
      description = "Port of the OpenAI-compatible HTTP API.";
    };

    wyoming = {
      enable = mkEnableOption "the Wyoming server, for Home Assistant";
      address = mkOption {
        type = types.str;
        default = "127.0.0.1";
        description = "Address of the Wyoming server.";
      };
      port = mkOption {
        type = types.port;
        default = 10300;
        description = "Port of the Wyoming server.";
      };
    };

    openFirewall = mkOption {
      type = types.bool;
      default = false;
      description = "Open the HTTP port, and the Wyoming port if enabled, in the firewall.";
    };

    modelId = mkOption {
      type = types.str;
      default = "nemotron-labs-unified-asr-0.6b";
      description = "The model id clients see in `/v1/models` and Wyoming's `info`.";
    };

    language = mkOption {
      type = types.str;
      default = "auto";
      example = "de";
      description = ''
        Language of requests that name none: one of the 25 supported ISO 639-1 codes, or
        `auto`, which lets the model identify it. Naming it is more accurate.
      '';
    };

    device = mkOption {
      type = types.enum [
        "cuda"
        "cpu"
      ];
      default = if cfg.package.cudaSupport or false then "cuda" else "cpu";
      defaultText = literalExpression ''if config.services.nemotron-asr.package.cudaSupport then "cuda" else "cpu"'';
      description = "Where inference runs.";
    };

    cuda.visibleDevices = mkOption {
      type = types.nullOr (types.listOf types.str);
      default = null;
      example = [ "1" ];
      description = ''
        Value of `CUDA_VISIBLE_DEVICES`, as device indices (in PCI bus order, as
        `nvidia-smi` lists them) or UUIDs. The first of them is used.
      '';
    };

    dtype = mkOption {
      type = types.enum [
        "f16"
        "f32"
      ];
      default = if cuda then "f16" else "f32";
      defaultText = literalExpression ''if device == "cuda" then "f16" else "f32"'';
      description = ''
        Precision of the encoder's matrix multiplications. CPUs have no fast half
        precision, so `f32` is faster there.
      '';
    };

    maxSegmentSeconds = mkOption {
      type = types.ints.positive;
      default = 60;
      description = ''
        Longest audio encoded in one pass. Longer audio is split at quiet points; memory
        grows with the square of this.
      '';
    };

    maxUploadMiB = mkOption {
      type = types.ints.positive;
      default = 256;
      description = "Largest accepted upload.";
    };

    streaming = {
      latency = mkOption {
        type = types.str;
        default = "low";
        example = "5.6,0.56,0.56";
        description = ''
          Latency of streaming (Wyoming, the Realtime API) unless a client asks for another
          with `delay`: `minimal` (0.16 s), `low` (0.56 s), `medium` (1.12 s), `high` (2.08 s),
          or `LEFT,CHUNK,RIGHT` context in seconds, multiples of 0.08. Lower latency costs
          accuracy and a step on the device per chunk.
        '';
      };

      maxStreams = mkOption {
        type = types.ints.between 1 65535;
        default = 16;
        description = "Most streams (Wyoming transcriptions, Realtime items) at once.";
      };

      finalPass = mkOption {
        type = types.enum [
          "offline"
          "streaming"
        ];
        default = "offline";
        description = ''
          Where the final transcript of streamed audio comes from: `offline` transcribes each
          utterance again with full context, which is more accurate than any streaming
          latency, for one more pass over it; `streaming` keeps the streamed text.
        '';
      };
    };

    extraArgs = mkOption {
      type = types.listOf types.str;
      default = [ ];
      description = "Further arguments for `nemotron-asr-server`.";
    };
  };

  config = mkIf cfg.enable {
    assertions = [
      {
        assertion = !cuda || cfg.package.cudaSupport or false;
        message = "services.nemotron-asr.device is cuda, but the package was built without CUDA (use nemotron-asr-cuda).";
      }
    ];

    networking.firewall.allowedTCPPorts = lib.optionals cfg.openFirewall (
      [ cfg.port ] ++ lib.optional cfg.wyoming.enable cfg.wyoming.port
    );

    systemd.services.nemotron-asr = {
      description = "nemotron-asr speech-to-text server";
      wantedBy = [ "multi-user.target" ];
      after = [ "network.target" ];
      environment = {
        RUST_LOG = lib.mkDefault "info";
      }
      // lib.optionalAttrs cuda { CUDA_DEVICE_ORDER = "PCI_BUS_ID"; }
      // lib.optionalAttrs (cfg.cuda.visibleDevices != null) {
        CUDA_VISIBLE_DEVICES = lib.concatStringsSep "," cfg.cuda.visibleDevices;
      };
      serviceConfig = {
        Type = "exec";
        ExecStart = "${lib.getExe cfg.package} ${lib.escapeShellArgs args}";
        Restart = "on-failure";
        RestartSec = 5;
        DynamicUser = true;
        UMask = "0077";

        # CUDA needs the GPU device nodes and /proc/driver/nvidia, and its JIT needs
        # writable executable memory.
        DevicePolicy = if cuda then "auto" else "closed";
        PrivateDevices = !cuda;
        ProcSubset = if cuda then "all" else "pid";
        MemoryDenyWriteExecute = !cuda;
        ProtectKernelModules = !cuda;

        CapabilityBoundingSet = "";
        NoNewPrivileges = true;
        PrivateTmp = true;
        ProtectSystem = "strict";
        ProtectHome = true;
        ProtectClock = true;
        ProtectControlGroups = true;
        ProtectHostname = true;
        ProtectKernelLogs = true;
        ProtectKernelTunables = true;
        ProtectProc = "invisible";
        RestrictAddressFamilies = [
          "AF_UNIX"
          "AF_INET"
          "AF_INET6"
        ];
        RestrictNamespaces = true;
        RestrictRealtime = true;
        RestrictSUIDSGID = true;
        LockPersonality = true;
        SystemCallArchitectures = "native";
        SystemCallFilter = [ "@system-service" ];
      };
    };
  };
}
