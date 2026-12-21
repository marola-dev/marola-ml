{
  description = "marola-ml — marola's offline Python: DSPy compile, fine-tune, marola-sea, the benchmark gate (MIP-0070)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
    # Upstream CUDA package for marola-gpt-serve on piabrota3.
    llama-cpp.url = "github:ggml-org/llama.cpp/b13584";
    # Tools, the just module and the lint toolchain. Bump with .github/workflows/*.yml's @tag.
    marola-devkit = {
      url = "github:marola-dev/marola-devkit/v0.20.4";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    # setup-ml-venv / setup-cuda-cache / python-cuda: the CUDA torch venv marola-sea trains in.
    cuda = {
      url = "github:h0ffmann/nix-config/labs/cuda?dir=labs/cuda";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs = { self, nixpkgs, flake-utils, marola-devkit, cuda, llama-cpp }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs { inherit system; };
        devkit = marola-devkit.lib.${system};
        # nixpkgs-unstable's hadolint 2.15.1 does not configure against GHC 9.12.4 (its spdx
        # dependency wants Cabal 3.16). The release binary is the same version CI downloads.
        hadolint =
          if system == "x86_64-linux" then
            pkgs.stdenvNoCC.mkDerivation {
              pname = "hadolint";
              version = "2.15.1";
              src = pkgs.fetchurl {
                url = "https://github.com/hadolint/hadolint/releases/download/v2.15.1/hadolint-Linux-x86_64";
                hash = "sha256-xxh9uU7u7KlWUZpq8XGtwxRTlBoed3lh9uaA9pfIxQc=";
              };
              dontUnpack = true;
              installPhase = ''
                install -Dm755 $src $out/bin/hadolint
              '';
            }
          else pkgs.hadolint;
        tools =
          builtins.filter (p: (p.pname or "") != "hadolint") devkit.tools ++ [ hadolint ];
        # Build native Ada kernels for piabrota3's installed NVIDIA driver.
        llamaCudaPackages = (import nixpkgs {
          inherit system;
          config = {
            allowUnfreePredicate = pkgs._cuda.lib.allowUnfreeCudaPredicate;
            cudaCapabilities = [ "8.9" ];
            cudaForwardCompat = false;
          };
        }).cudaPackages_13_5;
        llamaCuda = (llama-cpp.packages.${system}.cuda.override {
          cudaPackages = llamaCudaPackages;
          useWebUi = false;
        }).overrideAttrs (previous: {
          cmakeFlags = previous.cmakeFlags ++ [
            (pkgs.lib.cmakeFeature "LLAMA_BUILD_NUMBER" "13584")
            (pkgs.lib.cmakeFeature "LLAMA_BUILD_COMMIT" llama-cpp.shortRev)
          ];
        });
      in
      {
        packages = pkgs.lib.optionalAttrs (system == "x86_64-linux") {
          llama-cpp = pkgs.symlinkJoin {
            name = "llama-cpp-cuda-b13584";
            paths = [ llamaCuda ];
            nativeBuildInputs = [ pkgs.makeWrapper ];
            postBuild = ''
              for executable in llama-cli llama-server; do
                rm "$out/bin/$executable"
                # NixOS exposes the driver via /run/opengl-driver; piabrota3 uses Ubuntu's path.
                makeWrapper "${llamaCuda}/bin/$executable" "$out/bin/$executable" \
                  --prefix LD_LIBRARY_PATH : "${pkgs.lib.makeLibraryPath [
                    llamaCudaPackages.cuda_cudart
                    llamaCudaPackages.libcublas
                  ]}" \
                  --run 'if [ ! -r /run/opengl-driver/lib/libcuda.so.1 ] &&
                    [ -r /usr/lib/x86_64-linux-gnu/libcuda.so.1 ]; then
                    export LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libcuda.so.1''${LD_PRELOAD:+:$LD_PRELOAD}"
                  fi'
              done
            '';
          };
        };

        # Docker is the host's, as in every marola repo: `just benchmark` runs the pinned app image.
        # pdoc is `just api-docs`'s generator (MIP-0074 §5.2), not part of devkit.tools' python.
        devShells =
          let
            baseShell = {
              name = "marola-ml";
              packages = [ pkgs.ollama pkgs.python3Packages.pdoc pkgs.python3Packages.pyyaml ]
                ++ tools
                ++ pkgs.lib.optionals (system == "x86_64-linux") cuda.lib.${system}.tools;
              shellHook = devkit.shellHook + ''
                git config core.hooksPath .devkit/.githooks 2>/dev/null || true
                echo "marola-ml dev shell. Run 'just' to see available commands."
              '';
            };
          in
          {
            default = pkgs.mkShell baseShell;
          } // pkgs.lib.optionalAttrs (system == "x86_64-linux") {
            # The API docs job uses the default shell and needs only pdoc.
            inference = pkgs.mkShell (baseShell // {
              packages = baseShell.packages ++ [ self.packages.${system}.llama-cpp ];
            });
          };
      });
}
