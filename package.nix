{
  lib,
  rustPlatform,
  pkg-config,
  libopus,
  makeWrapper,
  symlinkJoin,
  addDriverRunpath,
  cudaPackages,
  config,
  cudaSupport ? config.cudaSupport or false,
  # The GPU's compute capability without the dot, e.g. "75" for Turing (RTX 20xx).
  cudaCapability ? "75",
}:
let
  # candle's kernel build looks for nvcc, headers and libraries in one tree.
  cudaToolkit = symlinkJoin {
    name = "cuda-toolkit-joined";
    paths = with cudaPackages; [
      cuda_nvcc
      cccl
      cuda_cudart
      libcublas
      libcublas.dev
      cuda_nvrtc
      cuda_nvrtc.dev
      libcurand
      libcurand.dev
    ];
  };
  # cudarc opens these with dlopen at runtime.
  cudaLibraryPath = lib.makeLibraryPath (
    with cudaPackages;
    [
      (lib.getLib cuda_cudart)
      (lib.getLib libcublas)
      (lib.getLib cuda_nvrtc)
      (lib.getLib libcurand)
    ]
  );
in
rustPlatform.buildRustPackage (finalAttrs: {
  pname = "nemotron-asr";
  version = "0.1.0";

  src = lib.fileset.toSource {
    root = ./.;
    fileset = lib.fileset.unions [
      ./Cargo.toml
      ./Cargo.lock
      ./crates
    ];
  };

  cargoLock.lockFile = ./Cargo.lock;

  nativeBuildInputs = [
    pkg-config
  ]
  ++ lib.optionals cudaSupport [
    makeWrapper
    cudaPackages.cuda_nvcc
  ];

  buildInputs = [
    libopus
  ]
  ++ lib.optionals cudaSupport (
    with cudaPackages;
    [
      cuda_cudart
      libcublas
      cuda_nvrtc
      libcurand
    ]
  );

  buildFeatures = lib.optionals cudaSupport [ "cuda" ];

  env = lib.optionalAttrs cudaSupport {
    CUDA_ROOT = "${cudaToolkit}";
    CUDA_COMPUTE_CAP = cudaCapability;
  };

  postFixup = lib.optionalString cudaSupport ''
    for bin in $out/bin/*; do
      wrapProgram "$bin" \
        --prefix LD_LIBRARY_PATH : "${cudaLibraryPath}" \
        --prefix LD_LIBRARY_PATH : "${addDriverRunpath.driverLink}/lib"
    done
  '';

  passthru = { inherit cudaSupport cudaCapability; };

  meta = {
    description = "Nemotron-Labs-Unified-ASR speech recognition in candle, with an OpenAI-compatible and Wyoming server";
    homepage = "https://github.com/oddlama/nemotron-asr-rs";
    license = with lib.licenses; [
      mit
      asl20
    ];
    mainProgram = "nemotron-asr-server";
    platforms = [ "x86_64-linux" ];
  };
})
