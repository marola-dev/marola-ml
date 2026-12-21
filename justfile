set shell := ["bash", "-euo", "pipefail", "-c"]
set allow-duplicate-recipes

# The devkit's shared recipes (uprd, pr, stack, issue-*, ...), from the tree `nix develop` links.
import? '.devkit/devkit.just'

default:
    @just --list

# Unpack the marola-corpus release pinned in corpus.version into .tmp/knowledge.
corpus-fetch:
    scripts/corpus-fetch.sh

# Unpack the app's resources tarball pinned in resources.version into .tmp/resources.
resources-fetch:
    scripts/resources-fetch.sh

# Tier 2 prep: chat-format JSONL from the DSPy demos, sea lore and the corpus.
finetune-dataset: corpus-fetch resources-fetch
    python3 finetune/build_dataset.py

# Layer 3: DPO preference pairs from the reviewer's reject/revise demos. MIP-0025 §4.3.
finetune-dpo-dataset: resources-fetch
    python3 finetune/build_dpo_dataset.py

# Tier 1: llama3.2 plus marola's persona/decoding as an Ollama model (finetune/Modelfile).
finetune-model base="llama3.2":
    mkdir -p .tmp && sed 's/^FROM .*/FROM {{ base }}/' finetune/Modelfile > .tmp/Modelfile && ollama create marola-llama3.2 -f .tmp/Modelfile

# Tier 2: a trained adapter on its own base, as the Ollama model `marola-sea-<preset>`.
finetune-adapter-model preset="tiny":
    #!/usr/bin/env bash
    set -euo pipefail
    from="$(python3 -c "import sys; sys.path.insert(0, 'finetune'); from train_lora import PRESETS; print(PRESETS['{{ preset }}']['ollama'])")"
    gguf="$PWD/finetune/out/{{ preset }}/adapter.gguf"
    [ -f "$gguf" ] || { echo "no adapter GGUF at $gguf — train it, then convert with llama.cpp's convert_lora_to_gguf.py" >&2; exit 1; }
    mkdir -p .tmp
    sed -e "s|^FROM .*|FROM $from|" -e "s|^ADAPTER .*|ADAPTER $gguf|" finetune/Modelfile.adapter > .tmp/Modelfile.adapter
    ollama create marola-sea-{{ preset }} -f .tmp/Modelfile.adapter

# Tier 2: QLoRA adapter. preset=tiny trains on CPU in minutes; small|base need more.
finetune-train preset="tiny" *args="":
    python3 finetune/train_lora.py --preset {{ preset }} {{ args }}

# Layer 3 training: DPO on top of an existing SFT adapter (`just finetune-train` first).
finetune-train-dpo preset="tiny" *args="":
    python3 finetune/train_dpo.py --preset {{ preset }} {{ args }}

# VRAM, RAM, disk and a rough ETA for a fine-tune on this machine, before starting it. MIP-0048.
finetune-preflight preset="tiny" *args="":
    python3 finetune/preflight.py --preset {{ preset }} {{ args }}

# Merge a LoRA adapter into its base and export GGUFs. MIP-0025 §5.1.
finetune-merge preset="tiny" llama_cpp="" *args="":
    python3 finetune/merge_export.py --preset {{ preset }} {{ if llama_cpp != "" { "--llama-cpp " + llama_cpp } else { "--dry-run" } }} {{ args }}

# Publish a trained .gguf to a Hugging Face model repo (MIP-0025 §5.1).
finetune-publish repo gguf base *args:
    python3 finetune/publish_hf.py --repo {{ repo }} --gguf {{ gguf }} --base-model {{ base }} {{ args }}

# Create/update the venv marola-sea trains in — labs/cuda's setup-ml-venv; call its
# bin/python-cuda afterwards, never bin/python.
# marola-gpt, marola's language model: a LoRA adapter on Muse Glimmer 1.5 (Apache-2.0),
# trained on the pinned marola-corpus (docs/adr/0004). The chain: corpus -> LoRA -> release -> Hugging Face.
# SEA_PYTHON is a Python with the Muse Glimmer environment installed (default python3). sea/nanogpt keeps 0.0.x's code.

# marola-gpt: the pinned marola-corpus, unpacked into .tmp/knowledge.
marola-gpt-prepare: corpus-fetch

# marola-gpt: train the Muse Glimmer QLoRA adapter into sea/out-marola-gpt (sea/finetune_tucano.py; --steps N, --lr X, --device auto|cpu|cuda).
marola-gpt-train *args="": corpus-fetch
    ${SEA_PYTHON:-python3} sea/finetune_tucano.py {{ args }}

# marola-gpt: continue a prompt with the adapter just trained, before it is a release.
marola-gpt-sample prompt="A água-viva" *args="":
    ${SEA_PYTHON:-python3} sea/ask.py "{{ prompt }}" --adapter sea/out-marola-gpt {{ args }}

# Compare the plain base, a published adapter, or a local candidate on Ocean Questions.
marola-gpt-eval *args="": resources-fetch
    ${SEA_PYTHON:-python3} sea/eval_ocean.py {{ args }}

# marola-gpt: the release directory sea/release/marola-gpt-<version>/ (adapter, licence, card, checksums).
marola-gpt-package version:
    ${SEA_PYTHON:-python3} sea/package.py --version {{ version }}

# marola-gpt: upload a packaged release to huggingface.co/h0ffmann/marola-gpt (public). A dry run unless args has --yes.
marola-gpt-publish version *args="":
    ${SEA_PYTHON:-python3} sea/publish_hf.py --version {{ version }} {{ args }}

# marola-gpt: the whole chain up to the release directory, then a dry run of the upload.
marola-gpt version: marola-gpt-train
    just marola-gpt-package {{ version }}
    just marola-gpt-publish {{ version }}

# Serve the Mistral 5 Nano MXFP4 GGUF on loopback with the expert weights in RAM.
marola-gpt-serve model parallel="1":
    "${LLAMA_SERVER:-llama-server}" --model "{{ model }}" --alias marola-mistral-nano --host 127.0.0.1 --port 8095 --ctx-size 4096 --parallel {{ parallel }} --n-gpu-layers all --cpu-moe --threads 12 --jinja --reasoning-effort low --reasoning-budget 48

# marola-gpt: ask local Mistral 5 Nano, or select a published adapter with --version X.Y.Z.
marola-gpt-ask prompt *args="":
    ${SEA_PYTHON:-python3} sea/ask.py "{{ prompt }}" {{ args }}

# marola-gpt: pull the pinned GGUF and create the `marola-gpt` Ollama model (sea/Modelfile.marola-gpt).
marola-gpt-model:
    ollama pull hf.co/h0ffmann/marola-gpt:Q4_K_M
    ollama create marola-gpt -f sea/Modelfile.marola-gpt

# RAG: chunk the pinned corpus and embed it into .tmp/rag.sqlite (nomic-embed-text via Ollama).
rag-index: corpus-fetch
    ${SEA_PYTHON:-python3} -m rag index --corpus .tmp/knowledge --store .tmp/rag.sqlite

# RAG: retrieve the passages a prompt would receive; --hybrid for FTS5 + cosine, --json for a tool.
rag-query question *args="": corpus-fetch
    ${SEA_PYTHON:-python3} -m rag query "{{ question }}" --store .tmp/rag.sqlite {{ args }}

# RAG: recall@k and MRR on rag/golden.json, the retrieval half of a model change.
rag-eval *args="": corpus-fetch
    ${SEA_PYTHON:-python3} -m rag eval --store .tmp/rag.sqlite --golden rag/golden.json {{ args }}

# marola-gpt release: tag main as marola-gpt-vX.Y.Z (next patch by default) and push it; the tag publishes via CD.
sea-release *args="":
    scripts/sea-release.sh {{ args }}

ml-venv *args:
    REQUIREMENTS=finetune/requirements.txt VENV_ROOT="${VENV_ROOT:-$HOME/.marola-ml-venv}" setup-ml-venv {{ args }}

# One-time host setup: the CUDA binary cache, so torchWithCuda is fetched, not compiled.
gpu-cache-setup *args:
    setup-cuda-cache {{ args }}

# Pull the published marola-sea GGUF from Hugging Face into Ollama as `marola-sea`.
marola-sea-pull preset="tiny" quant="Q4_K_M" owner="":
    scripts/marola-sea-pull.sh {{ preset }} {{ quant }} {{ owner }}

# Analyse a finished training run (HF trainer_state.json); `just training-logs <run-id>` for CI's.
analyze-training *args:
    #!/usr/bin/env bash
    set -euo pipefail
    if [ -n "{{ args }}" ]; then
        python3 scripts/analyze_training.py {{ args }}
    else
        root="${CKPT_ROOT:-../marola-checkpoints}/${PRESET:-tiny}"
        python3 scripts/analyze_training.py "$root/adapter" "$root/dpo-adapter"
    fi

# Download a marola-gpt publish run's logs (default: the latest) into .tmp/training-logs/.
training-logs run_id="":
    #!/usr/bin/env bash
    set -euo pipefail
    id="{{ run_id }}"
    [ -n "$id" ] || id="$(gh run list --workflow "marola-gpt publish" --limit 1 --json databaseId --jq '.[0].databaseId')"
    mkdir -p .tmp/training-logs
    gh run download "$id" --dir .tmp/training-logs
    echo "training-logs: run $id in .tmp/training-logs — analyse with: just analyze-training .tmp/training-logs/*/"

# The marola-local image (Dockerfile.local: Ollama with marola-llama3.2 in its store).
docker-build-local:
    docker build -f Dockerfile.local -t marola-ml:local .

# The pinned app image's --benchmark against the Ollama on :11434 (with `model` and
# nomic-embed-text:v1.5 pulled), then the gate. Needs docker.
benchmark model="marola-llama3.2": resources-fetch
    MAROLA_LOCAL_LLM_MODEL="{{ model }}" scripts/benchmark.sh
    just benchmark-gate

# The promotion gate on the newest data/benchmark-*.md (docker-local.yml runs the same).
benchmark-gate tolerance="0.05": resources-fetch
    python3 scripts/benchmark_gate.py check --new data --kept docs/benchmarks --questions .tmp/resources/benchmark_questions.json --tolerance {{ tolerance }}

# DSPy compile into .tmp/compiled (an LLM in the loop: see docs/3-development_prompt-compile.md for the cost).
compile-prompt *args:
    python3 dspy/compile_recommendation_prompt.py --out .tmp/compiled {{ args }}

# <out>/python/ pdoc, the devkit's api-docs.yml caller (MIP-0074 §5.2).
api-docs out=".tmp/api-docs":
    scripts/api-docs.sh --dir {{ out }}

# Every gate CI runs.
quality: corpus-fetch resources-fetch
    #!/usr/bin/env bash
    set -euo pipefail
    for tool in ruff shellcheck actionlint hadolint agents-check workflow-runners docs-lint; do command -v "$tool" >/dev/null || { echo "quality: $tool not installed — run inside 'nix develop'" >&2; exit 1; }; done
    just --list >/dev/null
    ruff check .
    ruff format --check .
    shellcheck --severity=error scripts/*.sh
    actionlint
    hadolint Dockerfile.local
    scripts/corpus-fetch.sh --self-test
    scripts/resources-fetch.sh --self-test
    scripts/app-image.sh --self-test
    scripts/benchmark.sh --self-test
    scripts/api-docs.sh --self-test
    scripts/marola-sea-pull.sh --self-test
    scripts/sea-release.sh --self-test
    python3 scripts/benchmark_gate.py --self-test
    python3 scripts/analyze_training.py --self-test
    python3 finetune/train_lora.py --self-test
    python3 finetune/preflight.py --self-test
    python3 finetune/merge_export.py --self-test
    python3 finetune/build_dataset.py --self-test
    python3 finetune/build_dpo_dataset.py --self-test
    python3 sea/corpus.py --self-test
    python3 sea/prepare_corpus.py --self-test
    python3 sea/finetune_tucano.py --self-test
    python3 sea/fork_check.py --self-test
    python3 sea/fork_check.py
    python3 sea/package.py --self-test
    python3 sea/publish_hf.py --self-test
    python3 sea/ask.py --self-test
    python3 sea/eval_ocean.py --self-test
    python3 -m rag --self-test
    python3 scripts/check-publish-runner.py workflow-runners
    agents-check
    docs-lint

# The devkit hooks' contract: fast checks at commit, the full gate at push.
precommit:
    ruff check .
    agents-check

prepush:
    just quality
