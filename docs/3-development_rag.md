# The RAG tool

`rag/` answers one question offline: given a question, which corpus passages should marola-gpt see?
It is the retrieval half of [MIP-0092](https://github.com/marola-dev/marola/blob/main/docs/MIPs/MIP-0092-marola-gpt-on-the-site.md)'s
answer box, and the harness for [marola-ml#4](https://github.com/marola-dev/marola-ml/issues/4). The
app's `KnowledgeStore` remains the serving layer; this is where a corpus or embedder change is
measured before it reaches the app.

## Commands

```bash
just rag-index                                   # chunk the pinned corpus and embed it
just rag-query "o que é uma corrente de retorno?" -- --hybrid --min-score 0.2
just rag-query "rip current" -- --json -k 6      # a stable shape for a tool or a test
just rag-eval                                    # recall@4 and MRR on rag/golden.json
python3 -m rag stats                             # what the index holds
python3 -m rag --self-test                       # standard library only
```

`rag-index` fetches the corpus pin first. The default store is `.tmp/rag.sqlite`; pass
`--store .tmp/rag.json` for the JSON index, `--vec` for a `sqlite-vec` table (needs
`rag/requirements.txt`), and `--offline` for the deterministic hashing embedder. `--offline` is a
smoke test: it proves the plumbing, not the retrieval quality.

## What it stores

Both stores hold the same record: chunk id, note path, title, source URL, text, the `safety` flag
and the vector. The SQLite store adds FTS5 for the lexical half. A query is cosine over every
vector by default; the corpus is small enough that a scan is milliseconds, and a separate vector
database would add a process and a port for no gain (MIP-0055 §4.4). At roughly 100 000 chunks the
brute-force scan stops being free, and `--vec` or a dedicated store is the next step.

The chunker is a copy of the app's `Corpus`: top-level `*.md` plus `safety/*.md` only, the first
`# ` line as the title, the first `Source:` line as the source, both removed from the text, and
neighbouring paragraphs merged while the chunk stays within 700 characters. A retrieval result
measured here therefore means the same thing in the app.

## The prefix trap

`nomic-embed-text` was trained with `search_document: ` on passages and `search_query: ` on
questions. Sending plain text drops retrieval quality, which is the likely cause of marola-ml#4's
regression. `rag/` adds the prefixes from the model name; `--embed-model` changes the choice, and
`bge-m3` gets none. The app has the same decision to make in its embedding client.

## Vector or hybrid

Vector search handles paraphrase ("afoga" vs "afogamento"); FTS5 handles a rare name, a DOI or a
number that cosine blurs. `--hybrid` fuses the two rankings with reciprocal rank fusion, so neither
scorer needs a common scale. Use vector for a quick check, hybrid for the evaluation and for a
prompt that must not miss a literal term. `--min-score` drops weak vector and hybrid hits; an empty
result is the refusal signal, not a prompt for the model's memory.

## Evaluation

`rag/golden.json` is a starter set: one question and the exact `Source:` URL that should be
retrieved. `rag-eval` reports recall@k and mean reciprocal rank, and exits non-zero below
`--min-recall`. A question whose source is not in the pinned corpus is reported as unavailable,
not counted as a miss, so a golden set can include a note that lands in a later corpus release.
Extend it with the questions the answer box actually receives; a change that lowers recall is a
regression even when the model's prose looks better.

## With marola-gpt

```bash
just rag-index
just marola-gpt-ask "o que é uma corrente de retorno?" -- --rag-store .tmp/rag.sqlite
```

`sea/ask.py` builds a numbered, cited prompt from the retrieved passages and ends it at
`### Resposta:`; the model continues the text, as it always does. The sources are printed on
stderr, and a store indexed by a different embedder is refused instead of answered as noise.
MIP-0092's serving path still builds the prompt in the app: the model never chooses the passages.

## Traps

- **Pin mismatch.** The index records the corpus tag and a content digest, plus the embedder model.
  A corpus bump or an embedder change invalidates it; `rag-index` rebuilds, and `rag-query` refuses
  a vector embedded by a different model.
- **The corpus README has no source.** Its chunks are indexed with an empty source and cannot be
  cited; the guard in MIP-0092 rejects an answer that cites a URL absent from the passages.
- **FTS5 tokenisation.** Accents and punctuation are handled by the `unicode61` tokenizer; a query
  with only punctuation returns no lexical hits, and hybrid falls back to the vector ranking.
- **The JSON store is not the app's index.** It mirrors the fields, but its fingerprint includes
  this tool's chunker and prefixes, so the app rebuilds its own index rather than trusting it.
