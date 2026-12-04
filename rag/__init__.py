"""rag: query marola-corpus through a vector store, for context and evaluation.

The package is the offline half of MIP-0092's retrieval path: it chunks the pinned corpus exactly
as marola-app does, embeds it with Ollama (task prefixes included), and stores the vectors in a
JSON index or a single SQLite file. `python3 -m rag --self-test` needs neither network nor extra
packages; `python3 -m rag index` is the one that talks to Ollama.
"""

__all__ = ["chunk", "embed", "store"]
