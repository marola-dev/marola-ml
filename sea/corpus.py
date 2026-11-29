"""corpus: the pinned marola-corpus, read the way marola-app reads it.

    python3 sea/corpus.py [--corpus DIR] [--self-test]

`corpus.version` names the release and `just corpus-fetch` unpacks it into `.tmp/knowledge` (or the
checkout named by `MAROLA_KNOWLEDGE_DIR`). This module is the one reader for training, packaging
and `rag/`: it lists the same files and records a content digest, so a release names the exact notes
that produced its adapter instead of only a tag. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PIN = ROOT / "corpus.version"
DEFAULT_PATH = ROOT / ".tmp" / "knowledge"
TAG = re.compile(r"^v\d+\.\d+\.\d+$")


def pin(root: Path = ROOT) -> str:
    """The marola-corpus tag fixed in `<root>/corpus.version`."""
    path = root / "corpus.version"
    value = path.read_text(encoding="utf-8").strip()
    if not TAG.fullmatch(value):
        raise SystemExit(f"corpus: {path} must hold a vX.Y.Z tag, got {value!r}")
    return value


def default_dir(root: Path = ROOT) -> Path:
    """`MAROLA_KNOWLEDGE_DIR` when set, else the checkout's fetched corpus."""
    override = os.environ.get("MAROLA_KNOWLEDGE_DIR")
    return Path(override) if override else root / ".tmp" / "knowledge"


def documents(directory: Path) -> list[Path]:
    """Every `.md` directly under the corpus, plus every `.md` directly under `safety/`.

    One level deep, exactly like marola-app's `Corpus.listFiles`: a stray subdirectory is not
    silently trained on or indexed.
    """
    found: list[Path] = []
    for sub in (directory, directory / "safety"):
        if sub.is_dir():
            found += [p for p in sub.iterdir() if p.is_file() and p.suffix == ".md"]
    return sorted(found)


def read_text(directory: Path) -> str:
    """All notes as one training string, sorted by path so two runs give the same bytes."""
    files = documents(directory)
    if not files:
        raise SystemExit(f"corpus: no .md under {directory}: run `just corpus-fetch` first")
    return "\n\n".join(p.read_text(encoding="utf-8").strip() for p in files) + "\n"


def digest(directory: Path) -> str:
    """sha256 over relative path and content of every note, independent of mtimes."""
    files = documents(directory)
    if not files:
        raise SystemExit(f"corpus: no .md under {directory}: run `just corpus-fetch` first")
    h = hashlib.sha256(b"marola-corpus\0")
    for path in files:
        h.update(path.relative_to(directory).as_posix().encode("utf-8"))
        h.update(b"\0")
        h.update(path.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def facts(directory: Path, root: Path = ROOT) -> dict:
    """What a model card records: the tag, the content digest, and the size of the input."""
    files = documents(directory)
    if not files:
        raise SystemExit(f"corpus: no .md under {directory}: run `just corpus-fetch` first")
    return {
        "corpus_version": pin(root),
        "corpus_sha256": digest(directory),
        "corpus_files": len(files),
        "corpus_bytes": sum(p.stat().st_size for p in files),
    }


def self_test() -> int:
    fails = 0

    def ok(cond: bool, label: str) -> None:
        nonlocal fails
        print(f"  {'ok  ' if cond else 'FAIL'} {label}")
        fails += 0 if cond else 1

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        corpus = root / "knowledge"
        (corpus / "safety").mkdir(parents=True)
        (corpus / "nested").mkdir()
        (corpus / "b.md").write_text("# B\n", encoding="utf-8")
        (corpus / "a.md").write_text("# A\n", encoding="utf-8")
        (corpus / "safety" / "c.md").write_text("# C\n", encoding="utf-8")
        (corpus / "nested" / "d.md").write_text("# D\n", encoding="utf-8")
        (corpus / "skip.txt").write_text("not a note", encoding="utf-8")
        (root / "corpus.version").write_text("v0.1.0\n", encoding="utf-8")

        names = [p.relative_to(corpus).as_posix() for p in documents(corpus)]
        ok(names == ["a.md", "b.md", "safety/c.md"], "one level deep, safety included, sorted")
        ok(read_text(corpus) == "# A\n\n# B\n\n# C\n", "notes joined by a blank line")
        first = digest(corpus)
        ok(first == digest(corpus), "the digest is stable")
        (corpus / "a.md").write_text("# A changed\n", encoding="utf-8")
        ok(first != digest(corpus), "the digest follows content, not mtime")
        got = facts(corpus, root)
        ok(
            got["corpus_version"] == "v0.1.0"
            and got["corpus_files"] == 3
            and len(got["corpus_sha256"]) == 64,
            "facts carry the tag, the file count and a sha256",
        )
        (root / "corpus.version").write_text("v0.1\n", encoding="utf-8")
        try:
            pin(root)
            ok(False, "a bad tag is refused")
        except SystemExit:
            ok(True, "a bad tag is refused")
        empty = root / "empty"
        empty.mkdir()
        for call in (read_text, digest):
            try:
                call(empty)
                ok(False, f"{call.__name__} refuses an empty corpus")
            except SystemExit:
                ok(True, f"{call.__name__} refuses an empty corpus")
    print("corpus self-test: " + ("ok" if not fails else f"{fails} failure(s)"))
    return 1 if fails else 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--corpus", type=Path, default=default_dir())
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    print(facts(a.corpus, a.root))
    return 0


if __name__ == "__main__":
    sys.exit(main())
