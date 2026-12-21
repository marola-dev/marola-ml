# Development

How this repo is built, checked, run and published. How every marola repo reviews, tests and
ships is the umbrella's [dev flow](https://docs.marola.dev/3-Ways-of-working/DEV-FLOW/) and
[CI/CD](https://docs.marola.dev/3-Ways-of-working/CI-CD/); this page is what differs here. Each
job has its own page: [the prompt compile](3-development_prompt-compile.md),
[the fine-tune](3-development_finetune.md), [the benchmark gate](3-development_benchmark-gate.md),
[external evaluation](3-development_external-eval.md), [the RAG tool](3-development_rag.md).

## Environment

```bash
nix develop     # the lint tools, the devkit's tools, ollama, pdoc; the CUDA venv helpers on x86_64-linux
just quality    # every gate CI runs, docs-lint included; fetches the pinned corpus and resources first
```

Docker is the host's: `just benchmark` runs the pinned app image against the Ollama on
`localhost:11434`. The gates need nothing beyond the standard library; the compile and the
training each have their own `requirements.txt` ([libraries](2-libraries.md)). `just quality`
downloads the two pinned release tarballs once per pin, so it needs the network the first time.

## GPU

CPU is enough for the `tiny` preset; anything from `base` up wants a GPU
([the preset ladder](3-development_finetune.md#iterating-on-a-local-machine-the-small-model-ladder)).

- `just finetune-preflight preset=<name>` measures VRAM, RAM and the disk the run writes to, and
  prints a rough ETA, before a run starts.
- `just gpu-cache-setup` (once per host) adds the CUDA binary cache, so CUDA torch is fetched,
  not compiled. `just ml-venv` then builds the training venv from `finetune/requirements.txt`
  (`$HOME/.marola-ml-venv` unless `VENV_ROOT` says otherwise). Run training with its
  `bin/python-cuda`, never `bin/python`.
- `--device auto` uses CUDA when it is there; `--device cuda` fails loudly when torch sees no card
  rather than training on CPU for a day; `--device hybrid` spills what does not fit in VRAM into
  CPU RAM.
- The devkit provides CPU and GPU temperature monitoring during long runs.

## The self-hosted runner

Set up the runner in the [marola-dev runner groups](https://github.com/organizations/marola-dev/settings/actions/runner-groups).
Create the `marola-gpt` group, allow the public `marola-ml` repository, and limit workflow
access to `marola-dev/marola-ml/.github/workflows/marola-gpt-publish.yml@refs/heads/main`.

In the organization's Actions runner settings, choose **New self-hosted runner → Linux → x64**.
Download and unpack the runner using GitHub's commands in a dedicated directory, such as
`~/.marola-runners/marola-ml-piabrota3`. Use the organization registration command and append
`--runnergroup marola-gpt --name piabrota3 --labels piabrota3`. Start it with `./run.sh` for
the first build. Check that the new runner is online and `nvidia-smi -L` lists the 4090 on
`hoffmann-MS-7D89`. The existing marola-site runner can keep its own registration.

If `nvidia-smi -L` reports a driver/library version mismatch, compare the version in
`/proc/driver/nvidia/version` (loaded module) with `modinfo -F version nvidia` (module on disk).
If Ubuntu reports a pending restart and the module on disk matches the installed NVML library,
restart the host during a maintenance window. After restart, run `nvidia-smi -L` and bring the
runner back online before dispatching the build.

After the workflow change is merged, use **Actions → marola-gpt publish → Run workflow** on
`main`. For the first run, use a new version, set `steps` to `10`, and leave `dry_run` checked.
The workflow checks the runner and host before starting. The devkit runner guard checks
every other workflow.

## CI

| Workflow | Runs on | Does |
|---|---|---|
| `ci.yml` | every PR, push to main | the devkit's static-ci (actionlint, hadolint, shellcheck, docs-lint), python-ci (ruff and every `--self-test`), the runner guard, agents-check, and the `api-docs` job (`just api-docs` as a check; on main, the output goes to the `api-docs` branch) |
| `docker-local.yml` | push to main touching the model, the pins or the gate; dispatch | build `Dockerfile.local`, benchmark it, move `:local` if the gate passes ([gate](3-development_benchmark-gate.md)) |
| `compile-prompt.yml` | dispatch | compile on an Ollama model inside the job, open a PR in marola-app |
| `marola-gpt-publish.yml` | dispatch on main | Muse Glimmer 1.5 4-bit QLoRA on piabrota3, release checks and optional Hugging Face upload |
| `notify-umbrella.yml` | push to main | ask the umbrella to move its pointer, and to rebuild docs.marola.dev when `README.md` or `docs/` changed |
| `bump-ready.yml` | `CI` completed on a `chore/devkit-v*` branch | tell the devkit the bump PR is green, so its `bump-merge` runs within minutes |
| `pr.yml`, `labels.yml` | PR events; dispatch | the PR body from its commits; the devkit's label set |

`ci.yml`'s static job clones the devkit at `v0.20.4` to run docs-lint, which static-ci has no input
for yet.

## The RAG tool

`rag/` is the retrieval half of a model change, offline from the app. It chunks the pinned corpus
with the app's contract (top-level notes plus `safety/`, title and source removed, paragraphs
merged up to 700 characters) and embeds it with `nomic-embed-text`, task prefixes included:

```bash
just rag-index                                  # .tmp/knowledge -> .tmp/rag.sqlite
just rag-query "o que é uma corrente de retorno?" -- --hybrid
just rag-eval                                   # recall@4 and MRR on rag/golden.json
python3 -m rag --self-test                      # no Ollama, no extra packages
```

The default store is one SQLite file with a float32 BLOB per chunk; `--vec` adds a `sqlite-vec`
table when that optional package is installed, and a `.json` path writes the inspectable JSON
index instead. `--offline` swaps Ollama for a deterministic hashing embedder, which is a smoke
test, not a quality option. `sea/ask.py --rag-store .tmp/rag.sqlite` feeds the retrieved passages
to marola-gpt before it continues the text. [The page](3-development_rag.md) has the ranking and
the traps.

## Secrets

| Secret | Used by | For |
|---|---|---|
| `HF_TOKEN` | `marola-gpt-publish.yml` | a fine-grained Hugging Face token with write access to the model repo (`h0ffmann/marola-gpt` for marola-gpt); not set yet |
| `PR_BOT_KEY` (with variable `PR_BOT_APP_ID`) | `compile-prompt.yml`, `notify-umbrella.yml`, `bump-ready.yml` | the PR in marola-app, opened as marola-pr-bot, and the umbrella and devkit dispatches (MIP-0086) |
| `GITHUB_TOKEN` | `docker-local.yml` | pushing to ghcr.io, and pulling the app image, a private package that has to grant this repo read access |

A local publish uses your own `huggingface-cli login`. No key goes in the repo.

## Cost and who may run what

This repo is where marola's money and irreversible steps are
([AGENTS.md](../AGENTS.md#cost--deployment-safety-hard-rule)).

| What | Cost | Who starts it |
|---|---|---|
| `just quality`, the self-tests, `just finetune-dataset` | free, seconds | anyone, an agent included |
| `just compile-prompt` on Ollama; `compile-prompt.yml` | free (a local model) | a person dispatches the workflow; locally, anyone |
| `just compile-prompt` on a paid model | cents to dollars | only after a human's go-ahead |
| `just benchmark`, `just finetune-train preset=tiny` | local compute, minutes | anyone, an agent included |
| `just marola-gpt-prepare`, `-train`, `-sample`, `-package`; `just marola-gpt-publish` without `--yes` | local compute, minutes; nothing leaves the machine | anyone, an agent included |
| `just finetune-publish` | an upload that cannot be taken back | a person, by hand |
| `marola-gpt-publish.yml` with dry_run off, `just marola-gpt-publish <v> --yes` | an upload that cannot be taken back | a person, by hand |

An agent dispatches no workflow and creates no tag or release: `.claude/settings.json` denies
`gh workflow run`, `gh release` and `git tag`.

## Publishing marola-gpt

See [Building marola-GPT](../README.md#building-marola-gpt) for CUDA requirements, a smoke
build and local packaging. The manual workflow accepts a release version and a training step count.
It builds and verifies the adapter by default. Publishing requires turning off `dry_run` and setting
the `HF_TOKEN` secret. The upload goes to `h0ffmann/marola-gpt` under `v<version>`.

The Llama path's former publish, `marola-sea-publish.yml` (SFT and DPO on the self-hosted runner,
GGUFs to `<owner>/marola-sea-<preset>-GGUF`, tags `marola-sea-v<N>`), was removed on 14 October
2026. Its models already on Hugging Face stay there, and `just marola-sea-pull` still pulls them;
`just finetune-publish` still uploads a GGUF by hand
([the fine-tune page](3-development_finetune.md#publishing-to-hugging-face-mip-0025-51-mip-0033-53)).

## Pins

| Pin | Is | Bump |
|---|---|---|
| `marola-image` | the app image, tag and digest, whose `--benchmark` is the benchmark | with `resources.version`, in one PR: the gate fails a run whose question ids differ from the pinned set ([gate](3-development_benchmark-gate.md#bumping-the-pins)) |
| `resources.version` | the app release whose `ml-resources-<tag>.tar.gz` holds the compiled prompts, sea lore and benchmark questions | with `marola-image` |
| `corpus.version` | the marola-corpus release the dataset and Layer 1 read | on its own |
| the devkit (`v0.20.4`) | `flake.nix`'s input, every workflow's `@tag` and `devkit-ref`, `ci.yml`'s two devkit checkouts, `.claude/settings.json`'s marketplace `ref` | all together, in one PR |

## API docs

The API docs readers see come from the `api-docs` branch, which `ci.yml`'s `api-docs` job rewrites on each
push to main. The README and `docs/` are this repo's pages on docs.marola.dev; `docs/benchmarks/`
stays off the site, and links to it become GitHub links.
