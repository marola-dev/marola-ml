"""Vector stores for the corpus: one portable JSON index and one SQLite file.

Both hold the same record and answer the same question. The JSON index is a single file that is
easy to copy and inspect; SQLite adds FTS5 for the lexical half of hybrid retrieval, and an
optional `sqlite-vec` table when that extension is installed. The default query is cosine over the
stored vectors: marola's corpus is tiny, and a brute-force scan is measured in milliseconds, so a
database server would add a process and a port for nothing (MIP-0055 §4.4, MIP-0092 §5.7).
"""

from __future__ import annotations

import array
import hashlib
import json
import math
import re
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .chunk import Chunk, digest, load_corpus
from .embed import Embedder, Prefixes

CHUNKER = "marola-app-Corpus-700"


@dataclass
class Record:
    id: str
    path: str
    title: str
    source: str
    text: str
    safety: bool
    vector: list[float]

    @classmethod
    def from_chunk(cls, chunk: Chunk, vector: list[float]) -> Record:
        return cls(
            id=chunk.id,
            path=chunk.path,
            title=chunk.title,
            source=chunk.source,
            text=chunk.text,
            safety=chunk.safety,
            vector=vector,
        )


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return 0.0 if na == 0.0 or nb == 0.0 else dot / (na * nb)


def rrf(rankings: list[list[str]], limit: int, k: int = 60) -> list[str]:
    """Reciprocal rank fusion: the rank is what counts, so two scorers need no common scale."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda item: (-scores[item], item))[:limit]


STOPWORDS = frozenset(
    "a o e é de da do das dos em no na nos nas para por que um uma uns umas com sem "
    "the and or of to in on for with what is are was were".split()
)


def tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def terms(text: str) -> list[str]:
    """Content words only: a short word or a function word is not a retrieval signal."""
    return [token for token in tokens(text) if len(token) >= 3 and token not in STOPWORDS]


def _pack(vector: list[float]) -> bytes:
    values = array.array("f", vector)
    if sys.byteorder != "little":
        values.byteswap()
    return values.tobytes()


def _unpack(blob: bytes) -> list[float]:
    values = array.array("f")
    values.frombytes(blob)
    if sys.byteorder != "little":
        values.byteswap()
    return values.tolist()


def fingerprint(model: str, corpus_digest: str, prefixes: Prefixes) -> str:
    raw = f"{CHUNKER}|{model}|{corpus_digest}|{prefixes.document}|{prefixes.query}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class Store(Protocol):
    path: Path
    model: str
    fingerprint: str
    dim: int

    def save(self, records: list[Record], fingerprint: str) -> None: ...

    def load(self) -> list[Record]: ...

    def search(self, vector: list[float], k: int) -> list[tuple[Record, float]]: ...

    def lexical(self, query: str, k: int) -> list[tuple[Record, float]]: ...

    def hybrid(self, query: str, vector: list[float], k: int) -> list[tuple[Record, float]]: ...

    def stats(self) -> dict: ...


class JsonStore:
    def __init__(self, path: Path, model: str = "") -> None:
        self.path = Path(path)
        self.model = model
        self.fingerprint = ""
        self.dim = 0

    def save(self, records: list[Record], fingerprint: str) -> None:
        if not records:
            raise ValueError("rag: refusing to write an empty index")
        self.dim = len(records[0].vector)
        self.fingerprint = fingerprint
        self.model = self.model or "unknown"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.model,
            "fingerprint": fingerprint,
            "dim": self.dim,
            "chunks": [
                {
                    "id": record.id,
                    "path": record.path,
                    "title": record.title,
                    "source": record.source,
                    "text": record.text,
                    "safety": record.safety,
                    "vector": record.vector,
                }
                for record in records
            ],
        }
        self.path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def load(self) -> list[Record]:
        if not self.path.exists():
            raise SystemExit(f"rag: no index at {self.path}: run `just rag-index` first")
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        self.model = payload.get("model", self.model)
        self.fingerprint = payload.get("fingerprint", "")
        records = [
            Record(
                id=chunk["id"],
                path=chunk.get("path", ""),
                title=chunk["title"],
                source=chunk["source"],
                text=chunk["text"],
                safety=bool(chunk.get("safety", False)),
                vector=chunk["vector"],
            )
            for chunk in payload["chunks"]
        ]
        self.dim = len(records[0].vector) if records else 0
        return records

    def search(self, vector: list[float], k: int) -> list[tuple[Record, float]]:
        scored = [(record, cosine(vector, record.vector)) for record in self.load()]
        return sorted(scored, key=lambda pair: (-pair[1], pair[0].id))[:k]

    def lexical(self, query: str, k: int) -> list[tuple[Record, float]]:
        wanted = set(terms(query))
        if not wanted:
            return []
        scored = []
        for record in self.load():
            found = wanted & set(terms(f"{record.title} {record.text}"))
            if found:
                scored.append((record, len(found) / len(wanted)))
        return sorted(scored, key=lambda pair: (-pair[1], pair[0].id))[:k]

    def hybrid(self, query: str, vector: list[float], k: int) -> list[tuple[Record, float]]:
        records = {record.id: record for record in self.load()}
        ranked = rrf(
            [
                [record.id for record, _ in self.search(vector, k * 2)],
                [record.id for record, _ in self.lexical(query, k * 2)],
            ],
            k,
        )
        return [
            (records[item], cosine(vector, records[item].vector))
            for item in ranked
            if item in records
        ]

    def stats(self) -> dict:
        records = self.load()
        return {
            "kind": "json",
            "path": str(self.path),
            "model": self.model,
            "fingerprint": self.fingerprint,
            "dim": self.dim,
            "chunks": len(records),
            "safety": sum(1 for record in records if record.safety),
        }


class SqliteStore:
    def __init__(self, path: Path, model: str = "", fts: bool = True, vec: bool = False) -> None:
        self.path = Path(path)
        self.model = model
        self.fingerprint = ""
        self.dim = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self._fts = fts
        self._vec = vec
        self._create()

    def _create(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS chunks (
                id TEXT PRIMARY KEY, path TEXT NOT NULL, title TEXT NOT NULL,
                source TEXT NOT NULL, text TEXT NOT NULL, safety INTEGER NOT NULL,
                vector BLOB NOT NULL
            );
            """
        )
        if self._fts:
            try:
                self.conn.execute(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts "
                    "USING fts5(id UNINDEXED, title, source, text)"
                )
            except sqlite3.OperationalError:
                self._fts = False
        self.conn.commit()

    def _meta(self, key: str, default: str = "") -> str:
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default

    def _set_meta(self, values: dict[str, str]) -> None:
        self.conn.executemany(
            "INSERT INTO meta(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            list(values.items()),
        )

    def save(self, records: list[Record], fingerprint: str) -> None:
        if not records:
            raise ValueError("rag: refusing to write an empty index")
        self.dim = len(records[0].vector)
        if any(len(record.vector) != self.dim for record in records):
            raise ValueError("rag: every vector must have the same dimension")
        self.fingerprint = fingerprint
        self.model = self.model or "unknown"
        with self.conn:
            self.conn.execute("DELETE FROM chunks")
            if self._fts:
                self.conn.execute("DELETE FROM chunk_fts")
            self.conn.executemany(
                "INSERT INTO chunks(id, path, title, source, text, safety, vector) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        record.id,
                        record.path,
                        record.title,
                        record.source,
                        record.text,
                        int(record.safety),
                        _pack(record.vector),
                    )
                    for record in records
                ],
            )
            if self._fts:
                self.conn.executemany(
                    "INSERT INTO chunk_fts(id, title, source, text) VALUES (?, ?, ?, ?)",
                    [(record.id, record.title, record.source, record.text) for record in records],
                )
            if self._vec:
                self._save_vec(records)
            self._set_meta(
                {
                    "model": self.model,
                    "fingerprint": fingerprint,
                    "dim": str(self.dim),
                    "chunker": CHUNKER,
                }
            )

    def _save_vec(self, records: list[Record]) -> None:
        try:
            import sqlite_vec  # type: ignore[import-not-found]
        except ImportError as error:
            raise SystemExit(
                "rag: --vec needs the sqlite-vec package (`pip install sqlite-vec`)"
            ) from error
        sqlite_vec.load(self.conn)
        self.conn.execute("DROP TABLE IF EXISTS chunk_vec")
        self.conn.execute(
            f"CREATE VIRTUAL TABLE chunk_vec USING vec0(id TEXT PRIMARY KEY, embedding float[{self.dim}])"
        )
        self.conn.executemany(
            "INSERT INTO chunk_vec(id, embedding) VALUES (?, ?)",
            [(record.id, sqlite_vec.serialize_float32(record.vector)) for record in records],
        )

    def _vec_ready(self) -> bool:
        if not self._vec:
            return False
        try:
            import sqlite_vec  # type: ignore[import-not-found]
        except ImportError:
            return False
        sqlite_vec.load(self.conn)
        row = self.conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'chunk_vec'"
        ).fetchone()
        return row is not None

    def load(self) -> list[Record]:
        rows = self.conn.execute(
            "SELECT id, path, title, source, text, safety, vector FROM chunks"
        ).fetchall()
        if not rows:
            raise SystemExit(f"rag: no index at {self.path}: run `just rag-index` first")
        self.model = self._meta("model", self.model)
        self.fingerprint = self._meta("fingerprint", "")
        self.dim = int(self._meta("dim", "0"))
        return [
            Record(
                id=row["id"],
                path=row["path"],
                title=row["title"],
                source=row["source"],
                text=row["text"],
                safety=bool(row["safety"]),
                vector=_unpack(row["vector"]),
            )
            for row in rows
        ]

    def search(self, vector: list[float], k: int) -> list[tuple[Record, float]]:
        if self._vec_ready():
            import sqlite_vec  # type: ignore[import-not-found]

            rows = self.conn.execute(
                "SELECT id, distance FROM chunk_vec WHERE embedding MATCH ? "
                "ORDER BY distance LIMIT ?",
                (sqlite_vec.serialize_float32(vector), k),
            ).fetchall()
            by_id = {record.id: record for record in self.load()}
            return [(by_id[row["id"]], 1.0 / (1.0 + row["distance"])) for row in rows]
        scored = [(record, cosine(vector, record.vector)) for record in self.load()]
        return sorted(scored, key=lambda pair: (-pair[1], pair[0].id))[:k]

    def _fts_query(self, query: str) -> str:
        words = terms(query)
        return " OR ".join(f'"{word}"' for word in words)

    def lexical(self, query: str, k: int) -> list[tuple[Record, float]]:
        if not self._fts:
            wanted = set(terms(query))
            if not wanted:
                return []
            scored = []
            for record in self.load():
                found = wanted & set(terms(f"{record.title} {record.text}"))
                if found:
                    scored.append((record, len(found) / len(wanted)))
            return sorted(scored, key=lambda pair: (-pair[1], pair[0].id))[:k]
        match = self._fts_query(query)
        if not match:
            return []
        try:
            rows = self.conn.execute(
                "SELECT id, bm25(chunk_fts, 0.0, 4.0, 2.0, 1.0) AS score FROM chunk_fts "
                "WHERE chunk_fts MATCH ? ORDER BY score LIMIT ?",
                (match, k),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        by_id = {record.id: record for record in self.load()}
        return [(by_id[row["id"]], -row["score"]) for row in rows if row["id"] in by_id]

    def hybrid(self, query: str, vector: list[float], k: int) -> list[tuple[Record, float]]:
        records = {record.id: record for record in self.load()}
        ranked = rrf(
            [
                [record.id for record, _ in self.search(vector, k * 2)],
                [record.id for record, _ in self.lexical(query, k * 2)],
            ],
            k,
        )
        return [
            (records[item], cosine(vector, records[item].vector))
            for item in ranked
            if item in records
        ]

    def stats(self) -> dict:
        records = self.load()
        return {
            "kind": "sqlite",
            "path": str(self.path),
            "model": self.model,
            "fingerprint": self.fingerprint,
            "dim": self.dim,
            "chunks": len(records),
            "safety": sum(1 for record in records if record.safety),
            "fts": self._fts,
            "sqlite_vec": self._vec_ready(),
        }


def open_store(path: Path, model: str = "", fts: bool = True, vec: bool = False) -> Store:
    suffix = Path(path).suffix.lower()
    if suffix in (".sqlite", ".sqlite3", ".db"):
        return SqliteStore(path, model=model, fts=fts, vec=vec)
    return JsonStore(path, model=model)


def index_corpus(corpus_dir: Path, store: Store, embedder: Embedder, batch: int = 16) -> dict:
    chunks = load_corpus(corpus_dir)
    vectors: list[list[float]] = []
    for start in range(0, len(chunks), max(1, batch)):
        texts = [chunk.text for chunk in chunks[start : start + max(1, batch)]]
        vectors += embedder.embed_documents(texts)
    if len(vectors) != len(chunks):
        raise RuntimeError(f"rag: {len(chunks)} chunks but {len(vectors)} vectors")
    records = [
        Record.from_chunk(chunk, vector) for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    store.model = embedder.model
    store.save(records, fingerprint(embedder.model, digest(corpus_dir), embedder.prefixes))
    return {
        "chunks": len(records),
        "dim": len(records[0].vector),
        "model": embedder.model,
        "fingerprint": store.fingerprint,
    }
