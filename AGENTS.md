# AGENTS.md

Instructions for any AI coding agent working in **marola-ml**. This is the repo layer
(MIP-0070 §5.1): the workspace rules live in the umbrella's
[AGENTS.md](https://github.com/marola-dev/marola/blob/main/AGENTS.md); this file says what this
repo is and where it differs.

<!-- invariants:start -->
## Org invariants

Non-negotiable in every marola repo; a repo may make these stricter, never looser (MIP-0070 §5.1).

- **Cost and deployment safety**: never provision or deploy a paid cloud resource without explicit human confirmation first ([AGENTS.md](AGENTS.md#cost--deployment-safety-hard-rule)).
- **No secrets in code**: never hardcode a key/connection string/secret; `.env.example` holds placeholders only ([AGENTS.md](AGENTS.md#cost--deployment-safety-hard-rule)).
- **The agent-ready gate**: an agent may only begin implementation on an issue carrying `agent-ready` ([AGENTS.md](AGENTS.md#issue-tracking-hard-rule)).
- **The two commit trailers**: commits carry two trailers and nothing else — `Tested:` and `Co-Authored-By: Claude <noreply@anthropic.com>` ([AGENTS.md](AGENTS.md#attribution-hard-rule)).
- **Phase discipline**: work one phase at a time; never start a later phase before the current one is done ([AGENTS.md](AGENTS.md#phase-discipline-hard-rule)).
<!-- invariants:end -->

## What this repo is

marola's offline Python, none of it on the app's request path: the DSPy prompt compile, the
fine-tune (marola-sea and marola-gpt), the RAG harness, and the benchmark gate with its kept runs.

- `dspy/`: compiles the summarizer and reviewer prompts the app replays
  (`recommendation_prompt.json`, `review_prompt.json`). It calls an LLM many times, so it is a
  manual step.
- `finetune/`: the Tier 1 Modelfile, the Tier 2 QLoRA + DPO recipe, dataset builders, merge/export,
  the Hugging Face publish. Torch, peft and trl stay behind lazy imports, so every script's
  `--self-test` runs on the standard library.
- `sea/`: marola-gpt, the LoRA adapter on Tucano-2b4. `corpus.py` is the one reader of the pinned
  notes and records their tag, sha256 and file count; `finetune_tucano.py` trains with early
  stopping; `package.py` refuses an adapter trained on a different corpus tree.
- `rag/`: chunks the pinned corpus exactly as the app does, embeds it with `nomic-embed-text` (task
  prefixes included), and stores it in a JSON index or one SQLite file with FTS5 and optional
  `sqlite-vec`. `rag/golden.json` is the starter retrieval set.
- `scripts/benchmark_gate.py` and `docs/benchmarks/`: the promotion gate and the kept runs it
  compares against. `scripts/analyze_training.py`, `scripts/marola-sea-pull.sh`: a training run's
  report, and pulling the published model into Ollama.
- `Dockerfile.local`: Ollama with `marola-llama3.2` and the benchmark's embedder
  (`nomic-embed-text:v1.5`) in its store, built and gated by `docker-local.yml`;
  `scripts/benchmark.sh` runs the pinned app image's `--benchmark` against it.

## What it consumes and produces (MIP-0070 §5.4)

| Direction | Contract | Pinned by |
|---|---|---|
| app → ml | The app image, whose `--benchmark` is the benchmark runner | `marola-image` (`ghcr.io/marola-dev/marola-app:jvm-<sha>@sha256:<digest>`, `scripts/app-image.sh`) |
| app → ml | The resources tarball `ml-resources-<tag>.tar.gz` on an app release: the compiled prompts, `sea_lore.json`, `benchmark_questions.json`. marola-app's `release.yml` attaches it to each `v*` tag | `resources.version`; `just resources-fetch` unpacks it into `.tmp/resources` |
| corpus → ml | `marola-corpus-<tag>.tar.gz`; the adapter records the tag and a content sha256 | `corpus.version`; `just corpus-fetch` unpacks it into `.tmp/knowledge` |
| ml → app | The compiled prompts, as a PR to the app's `core/src/main/resources/` (`compile-prompt.yml`) | The files in the app |
| ml → users | `ghcr.io/marola-dev/marola-ml:local` (`docker-local.yml`); marola-gpt on Hugging Face (`marola-gpt-publish.yml`) | Image tag; model repo |
| ml → umbrella | `README.md` and `docs/` (`notify-umbrella.yml`); pdoc of `finetune/` and `scripts/` on the `api-docs` branch (`ci.yml`'s `api-docs` job) | Pulled by the aggregator |
| ml → devkit | `bump-ready` when a devkit bump PR's CI ends green (`bump-ready.yml`) | Wakes the devkit's `bump-merge` |

No workflow here builds the app or reads its tree. Bump `marola-image` and `resources.version`
together: the gate fails a run whose question ids differ from the pinned question set.

## Commands

```bash
nix develop                  # the lint tools, the devkit's tools, the CUDA venv helpers; links .devkit
just quality                 # every gate CI runs (fetches the pinned corpus and resources first)
just finetune-dataset        # finetune/data/{train,eval}.jsonl
just benchmark               # the pinned app image's --benchmark on the local Ollama, then the gate
just compile-prompt          # DSPy into .tmp/compiled (costs LLM calls; see docs/3-development_prompt-compile.md)
just rag-index               # the pinned corpus -> .tmp/rag.sqlite (Ollama + nomic-embed-text)
just rag-eval                # recall@4 and MRR on rag/golden.json
just api-docs                # <out>/python/ pdoc, as `ci.yml`'s `api-docs` job runs it
```

The app's own recipes (`just run`, `just e2e`, `just ask`) run in an app checkout.

Where something lives across repos: `python3 .claude/skills/routing/scripts/route.py query
"<identifiers>"`, or `route.py wiring <term>` for what produces, pins or reads an artifact or a
dispatch. It is the vendored `routing` skill, which reads the umbrella's CI-built bundle with no
Nix (MIP-0084); a known keyword is `git grep`.

## Docs

`README.md` is the landing: what the repo is, how to run it, the repo map, its contracts, and
links. There is no `docs/index.md`. `docs/` holds numbered pages, not directories (MIP-0074 §5.2):
`1-design` (the four jobs, the module map), `2-libraries`, `3-development` (environment, GPU, the
self-hosted runner, CI, secrets, cost, publishing, pins) with `_prompt-compile`, `_finetune`,
`_benchmark-gate` and `_rag` beside it, and `4-research_marola-gpt-base-model` for the serving
base decision. The H1 is the nav label. `docs/benchmarks/` is the gate's kept record,
off the site. pdoc output is never committed: `ci.yml`'s `api-docs` job writes it to the `api-docs` branch,
and the README links it at https://docs.marola.dev/5-Repos/marola-ml/api-docs/python/ (a
relative `api-docs/python/` from the README is a path outside `docs/`, which the docs build
refuses); a `docs/` page may link it relatively. A decision that starts and ends here is an ADR at
`docs/adr/NNNN-<slug>.md`; anything crossing a repo boundary is an umbrella MIP.

- **Links**: relative inside the repo, written to work on GitHub (`../AGENTS.md`,
  `../dspy/compile_recommendation_prompt.py` from `docs/`); the docs build turns a link outside
  `docs/` into its GitHub blob URL at the built commit. Another repo or the umbrella is linked by
  `https://docs.marola.dev/…`, or by its GitHub URL for a file that is not a page.
- **Recipes**: a doc names only this repo's and the devkit's recipes. Any other (the app's
  `just run -- --summarize`) carries the checkout marker: "in a marola-app checkout" in the same
  sentence, or `# in a marola-app checkout` as a fence's first line.
- `just quality` runs `docs-lint` (MIP-0074 §7): it fails on a foreign recipe without the marker,
  another repo's paths (`core/`, `knowledge/`, …), a relative link that leaves the repo,
  `docs/index.md`, and stale split-era wording.

## Cost & deployment safety (hard rule)

As in the umbrella, and stricter here, because this repo is where the money is:

- `compile-prompt.yml` compiles against a model Ollama serves inside the job, never a paid
  endpoint. A local `just compile-prompt` against a paid model needs a human's go-ahead first.
- `marola-gpt-publish.yml` trains marola-gpt on a GitHub-hosted runner and uploads it to Hugging
  Face, which cannot be taken back. It runs on a pushed `marola-gpt-v*` tag on main (`just
  sea-release`, the owner's) and by hand (a dry run unless `dry_run` is off); never on a merge, and
  it may never gain a trigger a pull request can reach. An agent pushes no tag, so it never starts
  a publish. It keeps no artifact: a release belongs on Hugging Face. It replaced `marola-sea-publish.yml` on
  14 October 2026; the devkit's runner guard still names the old file, so a trigger added here is
  caught by review, not by `ci.yml`, until the devkit learns the new name
  ([publishing](docs/3-development.md#publishing-marola-gpt)).
- An agent does not dispatch workflows, create tags or releases (`.claude/settings.json` denies
  `gh workflow run`, `gh release` and `git tag`).

## Issue tracking (hard rule)

An agent starts work only on an issue carrying `agent-ready`, in this repo (MIP-0070 §5.7).

## Attribution (hard rule)

Commits carry `Tested:` and `Co-Authored-By: Claude <noreply@anthropic.com>`, as in the
umbrella.

## Phase discipline (hard rule)

The phase list is the umbrella's `docs/PHASES.md`. ML work serves the current phase.

## Style

Python 3.12, ruff (`ruff.toml`); standard library only outside the training scripts' lazy imports.
Every script keeps a `--self-test`, and a change to one starts with a failing case there. A gate
that reads an input fetches it first and fails on an empty one. Shell: `set -euo pipefail`,
shellcheck-clean, status output on stderr. Comments only for why, a trap, or a pointer, as the
umbrella's AGENTS.md spells out.
