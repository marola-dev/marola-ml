"""Embed text for retrieval.

Ollama's native `/api/embed` is the production path. `nomic-embed-text` was trained with task
prefixes, and sending plain text measurably loses retrieval quality (marola-ml#4), so the prefix
follows the model name unless the caller overrides it. `HashingEmbedder` is a deterministic,
offline stand-in for the self-test and for a smoke test without Ollama; it is not a quality option.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol

DEFAULT_OLLAMA = "http://127.0.0.1:11434"
DEFAULT_EMBED_MODEL = "nomic-embed-text"


@dataclass(frozen=True)
class Prefixes:
    document: str = ""
    query: str = ""


def prefixes_for(model: str) -> Prefixes:
    """The task prefixes a model was trained with; only nomic's are known here."""
    return (
        Prefixes("search_document: ", "search_query: ") if "nomic" in model.lower() else Prefixes()
    )


class Embedder(Protocol):
    model: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class OllamaEmbedder:
    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA,
        model: str = DEFAULT_EMBED_MODEL,
        batch: int = 16,
        timeout: int = 120,
        prefixes: Prefixes | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.batch = max(1, batch)
        self.timeout = timeout
        self.prefixes = prefixes if prefixes is not None else prefixes_for(model)

    def _request(self, texts: list[str]) -> list[list[float]]:
        body = json.dumps({"model": self.model, "input": texts}).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/api/embed",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as reply:
                payload = json.loads(reply.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
            raise RuntimeError(f"rag: Ollama at {self.base_url} failed: {error}") from error
        embeddings = payload.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            raise RuntimeError(f"rag: {self.model} returned no usable embeddings")
        return embeddings

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        prefixed = [self.prefixes.document + text for text in texts]
        out: list[list[float]] = []
        for start in range(0, len(prefixed), self.batch):
            out += self._request(prefixed[start : start + self.batch])
        return out

    def embed_query(self, text: str) -> list[float]:
        vectors = self._request([self.prefixes.query + text])
        return vectors[0]


class HashingEmbedder:
    """A normalized bag-of-words hash, deterministic across processes and machines."""

    model = "hashing-256"
    prefixes = Prefixes()

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in re.findall(r"\w+", text.lower()):
            hashed = int.from_bytes(
                hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(), "big"
            )
            vector[hashed % self.dim] += 1.0 if (hashed >> 63) & 1 else -1.0
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector] if norm else vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)
