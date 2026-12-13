{
  description = "Nemotron-Labs-Unified-ASR speech recognition in candle, with an OpenAI-compatible and Wyoming server";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { self, nixpkgs }:
    let
      inherit (nixpkgs) lib;
      systems = [ "x86_64-linux" ];
      forAllSystems =
        f:
        lib.genAttrs systems (
          system:
          f (
            import nixpkgs {
              inherit system;
              overlays = [ self.overlays.default ];
              # CUDA is unfree (the CUDA EULA); only nemotron-asr-cuda needs it.
              config.allowUnfreePredicate =
                p:
                builtins.all (
                  license: license.free or false || license.shortName or "" == lib.licenses.nvidiaCuda.shortName
                ) (lib.toList (p.meta.license or [ ]));
            }
          )
        );
      formatter =
        pkgs:
        pkgs.treefmt.withConfig {
          runtimeInputs = [
            pkgs.nixfmt
            pkgs.rustfmt
          ];
          settings = {
            on-unmatched = "info";
            formatter.nixfmt = {
              command = "nixfmt";
              includes = [ "*.nix" ];
            };
            formatter.rustfmt = {
              command = "rustfmt";
              options = [
                "--edition"
                "2024"
              ];
              includes = [ "*.rs" ];
            };
          };
        };
    in
    {
      overlays.default = final: _prev: {
        nemotron-asr = final.callPackage ./package.nix { };
        # cudarc 0.19 supports CUDA up to 13.4.
        nemotron-asr-cuda = final.callPackage ./package.nix {
          cudaSupport = true;
          cudaPackages = final.cudaPackages_13_4;
        };
        nemotron-asr-model = final.callPackage ./model.nix { };
      };

      nixosModules.default = {
        imports = [ ./module.nix ];
        nixpkgs.overlays = [ self.overlays.default ];
      };

      packages = forAllSystems (pkgs: {
        default = pkgs.nemotron-asr;
        inherit (pkgs) nemotron-asr nemotron-asr-cuda nemotron-asr-model;
      });

      formatter = forAllSystems formatter;

      checks = forAllSystems (pkgs: {
        # Builds and runs the tests.
        inherit (pkgs) nemotron-asr nemotron-asr-cuda;
        clippy = pkgs.nemotron-asr.overrideAttrs (old: {
          pname = "nemotron-asr-clippy";
          nativeBuildInputs = old.nativeBuildInputs ++ [ pkgs.clippy ];
          buildPhase = ''
            runHook preBuild
            cargo clippy --all-targets --offline -- --deny warnings
            runHook postBuild
          '';
          doCheck = false;
          installPhase = "touch $out";
          dontFixup = true;
        });
        formatting = (formatter pkgs).check self;
        # pkgs already has the overlay, and the test's nodes can't add one.
        nixos = import ./nix/test.nix {
          inherit pkgs;
          nixosModule = ./module.nix;
        };
      });

      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          inputsFrom = [ pkgs.nemotron-asr ];
          packages = [
            pkgs.clippy
            pkgs.rustfmt
            pkgs.rust-analyzer
            (formatter pkgs)
          ];
          RUST_SRC_PATH = "${pkgs.rustPlatform.rustLibSrc}";
        };
      });
    };
}
