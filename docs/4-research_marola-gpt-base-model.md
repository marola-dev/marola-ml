# Which base for marola-gpt on the 4090 host

Research note, 2026-11-29. It answers one question before
[MIP-0092](https://github.com/marola-dev/marola/blob/main/docs/MIPs/MIP-0092-marola-gpt-on-the-site.md)
stage 0: **which open model should marolaGPT actually serve from the maintainer's machine?** The
answer separates the model people meet (the answer box) from the model marola trains (the
educational artefact). Today they are the same 2B base-completion adapter, and that is the
reliability problem.

## 1. The three size classes

The literature has no single threshold, so this note uses the serving boundary that matters here:
what fits on one consumer GPU with a usable context.

| Class | Parameters | What it is good for | Fits here |
|---|---|---|---|
| **SLM** (small; the request's "SML") | up to ~3B | format, tone, classification, a brand demo; weak factual recall | yes, easily; CPU too |
| **MML** (medium) | ~7B–32B | grounded answering, instruction following, Portuguese prose, tool calls | yes at Q4/Q5 on 24 GB |
| **LLM** (large) | beyond ~32B | broad knowledge and harder reasoning | only with CPU offload or a second GPU; latency suffers |

`MML` is not a standard term; the useful distinction is that an SLM cannot reliably follow a
retrieval instruction, while an MML can. marola-gpt 0.1.0 is an SLM: its own card says it is not an
assistant, and the adapter begins to memorise the 5 005-token corpus after step 75.

## 2. The host, and the constraint that actually binds

| Resource | Value | Consequence |
|---|---|---|
| CPU | Intel i9, Ubuntu | runs Ollama, the app and the site proxy; not the token bottleneck |
| GPU | RTX 4090, 24 GB GDDR6X, ~1 008 GB/s | the hard limit: weights + KV cache must fit in ~21–22 GB usable |
| RAM | 192 GB | enough to offload a 70B at Q4 (~40 GB), but generation drops to a few tokens/s |
| Budget | $0 per token, already owned | no cloud API; the model must be open-weight and locally servable |

The 192 GB does **not** make a large model fast; it makes it possible. For a 20-second answer
budget the dense 27B class is the sweet spot, and a 3–4B active MoE is the speed option.

## 3. What marolaGPT must do

1. Answer **only** from retrieved corpus passages, in the page's language (pt-BR or en), and refuse
   when nothing passes. That is instruction following, not free continuation.
2. Never invent a number or a URL; MIP-0092's numeric guard is a backstop, not the first line.
3. Carry the safety footer when a passage is a safety note, and never say "pode entrar".
4. Answer in under 20 s, on one consumer GPU, with one request in flight.
5. Be redistributable: Apache-2.0 or equivalent, because marola publishes its model openly.

The current 2B base model fails (1) by construction. A stock instruction-tuned MML with a strict
retrieval prompt, or a LoRA on an instruct base, is the reliable shape.

## 4. Candidates on a 24 GB RTX 4090

Quantisation is Q4_K_M unless stated. VRAM is the weight file plus a modest KV cache; the
throughput figures are third-party measurements or vendor estimates, not measured on this host.

| Model | Params | ~VRAM (Q4) | Reported speed | Licence | Why it is here |
|---|---|---|---|---|---|
| **Qwen3.8-27B** | 27.3B dense | ~16.5 GB | ~48–51 tok/s | Apache-2.0 | strongest dense model that fits; strong PT-BR and instruction following; 262K context |
| **Gemma 4 26B-A4B** | 25.8B total, 3.8B active | ~16–17 GB | ~85–107 tok/s | Apache-2.0 (reported) | MoE speed with MML quality; 256K context; multimodal |
| Gemma 4 31B | 30.7B dense | ~20 GB | ~41–49 tok/s | Apache-2.0 (reported) | better strict tool calls, less context headroom |
| Gemma 4 12B | 12B | ~8.6 GB | ~100 tok/s | Apache-2.0 (reported) | fast, leaves room for a long context; weaker recall |
| gpt-oss-20B | 20B MoE | ~14 GB | ~55–70 tok/s | Apache-2.0 | very fast, clean tool calls; Portuguese is not its focus |
| Mistral Small 3.2 | 24B | ~15 GB | ~45–55 tok/s | Apache-2.0 | solid European Portuguese; smaller ecosystem here |
| Tucano-2b4 | 2.44B | ~5 GB | CPU-viable | Apache-2.0 | current base; native PT-BR, 2 048 context, **base not instruct** |
| Tucano 2 (3.7B Instruct) | up to 3.7B | ~3 GB | fast | Apache-2.0 (reported) | 2026 Portuguese suite with RAG/tool-use post-training; the natural 0.2.0 base |
| Sabiá-3 / S5-nano | — | — | API or GGUF | not confirmed open | best PT-BR quality claim, but the official docs are API-first; verify the card before counting on weights |

Two claims in the table deserve suspicion. The Gemma 4 licence is reported as Apache-2.0 by the
2026 round-ups, but Google has changed its licence before; read the model card before shipping.
Sabiá-3 is described as open-weight by a third-party guide, while Maritaca's own docs present the
family as an API and call only S5-nano open; do not plan around Sabiá weights until the card says
so.

## 5. Recommendation

**Serve Qwen3.8-27B at Q4_K_M for the public answer box; keep marola-gpt as the trained SLM, and
move its next base to Tucano 2 3.7B Instruct.**

That is two models with two jobs, which is honest and cheaper than pretending one 2B adapter can do
both:

| Role | Model | Why |
|---|---|---|
| The answer box (MIP-0092 v1) | Qwen3.8-27B, Q4_K_M, `temperature 0.2` | instruction following + PT-BR + fits 24 GB with context; a stock instruct model needs no new training to be reliable |
| The brand / educational model | marola-gpt 0.1.0 (Tucano-2b4 + LoRA) | it is marola's own artefact; keep it for the story, the `ask` demo and the paper |
| marola-gpt 0.2.0 | Tucano 2 3.7B Instruct + LoRA | native Portuguese, instruct base, Apache-2.0, trainable on the existing CPU/GPU path |
| If latency dominates | Gemma 4 26B-A4B | ~2× the tokens/s at the same VRAM, at some quality cost |

Why not Qwen3.8-27B as the 0.2.0 training base? It is a 27B multimodal checkpoint with hybrid
attention; a QLoRA run on one 4090 is possible but the current publish workflow trains on a
GitHub-hosted CPU, and a 27B merge is not a CPU job. Moving the publish path to a GPU is a separate
decision with a real cost. The 3.7B Tucano keeps the "Portuguese from scratch" identity and the
current pipeline.

Why not a 70B? At Q4 it is ~40 GB. The 192 GB of RAM can hold it, but generation falls to single
digits of tokens/s and the 20 s budget dies. It is a batch model on this host, not an answer box.

## 6. Serving notes for the 4090

```text
# Ollama, one slot, a pinned tag, a context that leaves KV room.
OLLAMA_NUM_PARALLEL=1
OLLAMA_MAX_LOADED_MODELS=1
OLLAMA_KEEP_ALIVE=30m
OLLAMA_CONTEXT_LENGTH=8192
```

- Q4_K_M at ~16.5 GB leaves ~5 GB for the KV cache and compute buffers at 8K context. A 32K
  context is possible; measure it, and use a Q8 KV cache before dropping the model to Q3.
- Keep the embedding model (`nomic-embed-text`, 768 dimensions) on the same host; it is small and
  avoids a second service.
- The site's server owns the limit and the log; Ollama's queue is back-pressure, not a rate
  limiter (MIP-0092 §4.2).
- The 4090 is a desktop card: uptime is best-effort, and the widget hides when `/api/chat/health`
  fails.

## 7. How to decide with evidence

Do not pick from this table alone. The repo now has the harness:

1. `just rag-index` and `just rag-eval` measure retrieval recall@k and MRR on the pinned corpus;
   a model cannot answer what retrieval never returns.
2. Run the same 20-question golden set through each candidate with the MIP-0092 prompt, and record
   (a) answer correctness against the passage, (b) refusal on off-corpus questions, (c) p95
   latency, (d) tokens/s. Ten answers read by a person beat a leaderboard.
3. Re-run after a corpus bump. `corpus.version` and the content digest are recorded in
   `train_state.json` and the model card, so a release cannot silently claim notes it never saw.
4. Keep the safety set separate: a candidate that answers "pode entrar" fails regardless of its
   Portuguese.

## 8. Risks and open questions

- **The recommendation is a starting point, not a measurement.** No candidate has been run on this
  host; the throughput numbers are third-party.
- **Licence drift.** Verify each model card at the tag actually pulled, not the family page.
- **Portuguese quality is not one number.** PoETa v2 shows Tucano 2.4B failing some few-shot
  formats; a native-Portuguese base can still lose to a multilingual MML on instruction following.
- **Distillation and scraping.** A public box on a stock model has the same exposure as MIP-0092
  describes; rate limits and a `robots.txt` remain the controls.
- **Two models double the surface.** Keep the answer model and marola-gpt in separate Ollama
  models with separate tags, and never let the site choose which one answers.

## Sources checked on 2026-11-29

- [MIP-0092](https://github.com/marola-dev/marola/blob/main/docs/MIPs/MIP-0092-marola-gpt-on-the-site.md)
  — the serving design, the 20 s budget, the retrieval gate.
- [Tucano-2b4 model card](https://huggingface.co/TucanoBR/Tucano-2b4) — 2.44B, Apache-2.0,
  2 048-token context, base checkpoint.
- [Tucano 2: Better Open Source LLMs for Portuguese](https://arxiv.org/abs/2603.03543) — the 2026
  suite, 0.5–3.7B, Base/Instruct/Think, RAG and tool-use post-training.
- [PoETa v2](https://arxiv.org/html/2511.17808) — Tucano 2.4B's few-shot weaknesses.
- [Best Local AI Models for RTX 4090](https://modelfit.io/gpu/rtx-4090) (updated 2026-11-27) —
  Qwen3.8-27B ~51 tok/s, ~16.5 GB; Gemma 4 26B-A4B ~168 tok/s estimate.
- [Best Local LLMs for RTX 4090: 6 Models Benchmarked](https://atomic.chat/blog/guides/best-local-llms-for-rtx-4090)
  (2026-09-21) — Qwen3.8-27B 48.5 tok/s at 32K, Gemma 4 12B 99.7 tok/s, Gemma 4 31B 48.7 tok/s.
- [Best Local LLM for 24GB VRAM](https://openclawdc.com/blog/best-local-llm-24gb-vram)
  (2026-10-13) — Qwen3.8-27B at 4 bits, ~16.35 GB, 128K with a Q8 cache.
- [Best Local LLMs for Brazilian Portuguese](https://www.promptquorum.com/local-llms/best-local-llms-portuguese-language-2026)
  (2026-08-28) — Qwen3 8B and Qwen3.8-27B for PT-BR; Sabiá-3's open-weight status is the guide's
  claim, not a model card.
- [Maritaca's models](https://docs.maritaca.ai/en/models) — the Sabiá family is API-first; S5-nano
  is the open-weight member.

## Not checked

- Any candidate's tokens/s, VRAM or answer quality on the actual i9/4090 host.
- The exact licence text at each candidate's current tag.
- Whether Ollama serves each 2026 architecture with the same quality as llama.cpp; GGUF conversion
  can lag a release.
- Portuguese safety phrasing under the MIP-0092 guard; the golden set is retrieval-only today.
