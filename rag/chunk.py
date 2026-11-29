"""Chunk the marola corpus the way marola-app's `Corpus` does.

The app reads each note, takes the first `# ` line as the title and the first `Source:` line as the
source, drops both, splits the body on blank lines and merges neighbouring paragraphs up to 700
characters. A chunk is therefore a paragraph-ish claim that can be cited on its own. Keeping this
copy byte-compatible matters: a retrieval result measured here has to mean the same thing in the
app. Standard library only.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

MAX_CHUNK_CHARS = 700
PARAGRAPH_BREAK = re.compile(r"\n\s*\n")


@dataclass(frozen=True)
class Chunk:
    """One citable unit, with the note it came from."""

    id: str
    path: str
    title: str
    source: str
    text: str
    safety: bool

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError("a chunk needs text")

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "path": self.path,
            "title": self.title,
            "source": self.source,
            "text": self.text,
            "safety": self.safety,
        }


def corpus_files(directory: Path) -> list[Path]:
    """Top-level `.md` files plus `safety/*.md`, one level deep, sorted by path."""
    found: list[Path] = []
    for sub in (directory, directory / "safety"):
        if sub.is_dir():
            found += [p for p in sub.iterdir() if p.is_file() and p.suffix == ".md"]
    return sorted(found)


def _id(path: str, title: str, source: str, text: str, safety: bool) -> str:
    raw = f"{path}\0{title}\0{source}\0{int(safety)}\0{text}".encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def chunk_document(markdown: str, safety: bool = False, path: str = "") -> list[Chunk]:
    lines = markdown.splitlines()
    title = next((line[2:].strip() for line in lines if line.startswith("# ")), "")
    source = next((line[7:].strip() for line in lines if line.lower().startswith("source:")), "")
    body = "\n".join(
        line
        for line in lines
        if not line.startswith("# ") and not line.lower().startswith("source:")
    )
    paragraphs = [p.strip() for p in PARAGRAPH_BREAK.split(body) if p.strip()]
    chunks: list[Chunk] = []
    for text in _merge_up_to(paragraphs, MAX_CHUNK_CHARS):
        chunks.append(
            Chunk(
                id=_id(path, title, source, text, safety),
                path=path,
                title=title,
                source=source,
                text=text,
                safety=safety,
            )
        )
    return chunks


def _merge_up_to(paragraphs: list[str], maximum: int) -> list[str]:
    merged: list[str] = []
    for paragraph in paragraphs:
        if merged and len(merged[-1]) + len(paragraph) + 2 <= maximum:
            merged[-1] += "\n\n" + paragraph
        else:
            merged.append(paragraph)
    return merged


def load_corpus(directory: Path) -> list[Chunk]:
    """Every chunk of every note, or a clear failure when the corpus is not fetched."""
    files = corpus_files(directory)
    if not files:
        raise SystemExit(f"rag: no .md under {directory}: run `just corpus-fetch` first")
    chunks: list[Chunk] = []
    for file in files:
        safety = file.parent.name == "safety"
        chunks += chunk_document(
            file.read_text(encoding="utf-8"),
            safety=safety,
            path=file.relative_to(directory).as_posix(),
        )
    return chunks


def digest(directory: Path) -> str:
    """sha256 over relative path and content, so a stale index is detectable without mtimes."""
    files = corpus_files(directory)
    if not files:
        raise SystemExit(f"rag: no .md under {directory}: run `just corpus-fetch` first")
    h = hashlib.sha256(b"marola-corpus\0")
    for file in files:
        h.update(file.relative_to(directory).as_posix().encode())
        h.update(b"\0")
        h.update(file.read_bytes())
        h.update(b"\0")
    return h.hexdigest()
