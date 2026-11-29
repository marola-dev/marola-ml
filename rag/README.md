# rag

Query the pinned corpus through a vector store, for context and evaluation. It is the offline half
of [MIP-0092](https://github.com/marola-dev/marola/blob/main/docs/MIPs/MIP-0092-marola-gpt-on-the-site.md)'s
retrieval path; the app's `KnowledgeStore` remains the serving layer.

```bash
just rag-index                    # .tmp/knowledge -> .tmp/rag.sqlite, via nomic-embed-text
just rag-query "o que é uma corrente de retorno?"
just rag-eval                     # recall@4 and MRR on rag/golden.json
python3 -m rag --self-test        # no network, no extra packages
```

`index` writes, `query` reads. `--hybrid` fuses cosine and FTS5 by reciprocal rank; `--offline`
swaps Ollama for a deterministic hashing embedder (a smoke test, not a quality option).
`--vec` writes a `sqlite-vec` table when that optional package is installed. The JSON store is one
inspectable file; the SQLite store is one file with the same records.

The chunker keeps the app's contract: top-level `*.md` plus `safety/*.md`, title and `Source:` line
removed, paragraphs merged up to 700 characters, `safety` marked. `nomic-embed-text` gets
`search_document: ` / `search_query: ` prefixes automatically; sending plain text is the regression
in [marola-ml#4](https://github.com/marola-dev/marola-ml/issues/4).

See [the development page](../docs/3-development_rag.md) for the commands and the traps.
