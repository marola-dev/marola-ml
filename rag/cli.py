"""Command line: index the pinned corpus, query it, and score a golden set.

    python3 -m rag index --store .tmp/rag.sqlite
    python3 -m rag query "o que é uma corrente de retorno?" --store .tmp/rag.sqlite
    python3 -m rag query "..." --hybrid --json
    python3 -m rag eval --store .tmp/rag.sqlite --golden rag/golden.json
    python3 -m rag --self-test

`index` is the only command that writes. `query` prints the passages a prompt would receive, with
their source URLs, so an answer can cite them instead of inventing them. `--offline` swaps Ollama
for the deterministic hashing embedder: useful for a smoke test, never for production quality.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path

from .chunk import chunk_document, digest, load_corpus
from .embed import DEFAULT_EMBED_MODEL, DEFAULT_OLLAMA, Embedder, HashingEmbedder, OllamaEmbedder
from .store import JsonStore, Record, SqliteStore, Store, index_corpus, open_store, rrf

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STORE = ROOT / ".tmp" / "rag.sqlite"
GOLDEN = ROOT / "rag" / "golden.json"


def default_corpus() -> Path:
    override = os.environ.get("MAROLA_KNOWLEDGE_DIR")
    return Path(override) if override else ROOT / ".tmp" / "knowledge"


def make_embedder(args: argparse.Namespace) -> Embedder:
    if args.offline:
        return HashingEmbedder()
    return OllamaEmbedder(args.ollama_url, args.embed_model, batch=args.batch)


def require_match(store: Store, embedder: Embedder) -> None:
    """A query embedded by one model against an index built by another is noise, not a result."""
    if store.model and store.model != embedder.model:
        raise SystemExit(
            f"rag: {store.path} was indexed with {store.model}, not {embedder.model}; "
            "re-index it or pass the matching --embed-model"
        )


def hits_for(
    store: Store, embedder: Embedder, question: str, k: int, mode: str, min_score: float = 0.0
) -> list[tuple[Record, float]]:
    vector = embedder.embed_query(question)
    if mode == "lexical":
        return store.lexical(question, k)
    if mode == "hybrid":
        hits = store.hybrid(question, vector, k)
    else:
        hits = store.search(vector, k)
    return [(record, score) for record, score in hits if score >= min_score]


def as_json(hits: Iterable[tuple[Record, float]]) -> list[dict]:
    return [
        {
            "rank": rank,
            "score": round(score, 6),
            "id": record.id,
            "title": record.title,
            "source": record.source,
            "safety": record.safety,
            "path": record.path,
            "text": record.text,
        }
        for rank, (record, score) in enumerate(hits, start=1)
    ]


def print_hits(hits: list[tuple[Record, float]]) -> None:
    if not hits:
        print("rag: no passage passed; refuse instead of answering from the model's memory")
        return
    for rank, (record, score) in enumerate(hits, start=1):
        label = "safety" if record.safety else "note"
        print(f"[{rank}] {record.title}  ({label}, score {score:.3f})")
        print(f"    {record.source or 'no source'}")
        print(f"    {record.text}")


def load_golden(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    questions = payload.get("questions")
    if not isinstance(questions, list) or not questions:
        raise SystemExit(f"rag: {path} has no questions")
    wanted = {"id", "question", "source"}
    for item in questions:
        if not wanted <= set(item):
            raise SystemExit(f"rag: {path}: every question needs {sorted(wanted)}")
    return questions


def evaluate(store: Store, embedder: Embedder, questions: list[dict], k: int, mode: str) -> dict:
    available = {record.source for record in store.load()}
    rows, reciprocal, eligible = [], 0.0, 0
    for item in questions:
        hits = hits_for(store, embedder, item["question"], k, mode)
        top = hits[0][0].source if hits else ""
        if item["source"] not in available:
            rows.append(
                {
                    "id": item["id"],
                    "question": item["question"],
                    "source": item["source"],
                    "rank": None,
                    "top": top,
                    "available": False,
                }
            )
            continue
        eligible += 1
        rank = next(
            (i for i, (record, _) in enumerate(hits, start=1) if record.source == item["source"]),
            None,
        )
        reciprocal += 1.0 / rank if rank else 0.0
        rows.append(
            {
                "id": item["id"],
                "question": item["question"],
                "source": item["source"],
                "rank": rank,
                "top": top,
                "available": True,
            }
        )
    found = sum(1 for row in rows if row["rank"])
    return {
        "questions": len(rows),
        "available": eligible,
        "unavailable": len(rows) - eligible,
        "k": k,
        "mode": mode,
        "recall": round(found / eligible, 4) if eligible else 0.0,
        "mrr": round(reciprocal / eligible, 4) if eligible else 0.0,
        "results": rows,
    }


def cmd_index(args: argparse.Namespace) -> int:
    store = open_store(args.store, model=args.embed_model, vec=args.vec)
    embedder = make_embedder(args)
    info = index_corpus(args.corpus, store, embedder, batch=args.batch)
    info["store"] = str(args.store)
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    store = open_store(args.store)
    store.load()
    embedder = make_embedder(args)
    require_match(store, embedder)
    hits = hits_for(store, embedder, args.question, args.k, args.mode, args.min_score)
    if args.json:
        print(json.dumps(as_json(hits), ensure_ascii=False, indent=2))
    else:
        print_hits(hits)
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    store = open_store(args.store)
    store.load()
    print(json.dumps(store.stats(), ensure_ascii=False, indent=2))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    store = open_store(args.store)
    store.load()
    embedder = make_embedder(args)
    require_match(store, embedder)
    report = evaluate(store, embedder, load_golden(args.golden), args.k, args.mode)
    print(json.dumps(report, ensure_ascii=False, indent=2) if args.json else render(report))
    return 0 if report["recall"] >= args.min_recall else 1


def render(report: dict) -> str:
    lines = [
        f"recall@{report['k']}: {report['recall']:.2f}   mrr: {report['mrr']:.2f}   "
        f"({report['available']} available, {report['unavailable']} not in this corpus, "
        f"{report['mode']})"
    ]
    for row in report["results"]:
        if not row["available"]:
            mark = "N/A"
        else:
            mark = f"hit {row['rank']}" if row["rank"] else "MISS"
        lines.append(f"  {mark:>7}  {row['id']}  top={row['top'] or '—'}")
    return "\n".join(lines)


def self_test() -> int:
    fails = 0

    def ok(cond: bool, label: str) -> None:
        nonlocal fails
        print(f"  {'ok  ' if cond else 'FAIL'} {label}")
        fails += 0 if cond else 1

    markdown = (
        "# Rip currents\n"
        "Source: https://example.test/rip\n\n"
        "A rip current is a narrow channel of water moving away from the beach.\n\n"
        "It does not pull a swimmer under; it carries them away from the sand.\n"
    )
    chunks = chunk_document(markdown, path="rip.md")
    ok(len(chunks) == 1, "short neighbouring paragraphs merge into one chunk")
    ok(chunks[0].title == "Rip currents" and chunks[0].source.endswith("/rip"), "title and source")
    ok(
        "Source:" not in chunks[0].text and "# " not in chunks[0].text,
        "provenance is not in the text",
    )
    ok(chunks[0].id == chunk_document(markdown, path="rip.md")[0].id, "the id is stable")
    long = "# T\nSource: s\n\n" + ("x" * 500) + "\n\n" + ("y" * 100)
    ok(len(chunk_document(long)) == 1, "two paragraphs under 700 characters merge")
    long = "# T\nSource: s\n\n" + ("x" * 500) + "\n\n" + ("y" * 300)
    ok(len(chunk_document(long)) == 2, "a merge past 700 characters does not happen")

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        corpus = root / "knowledge"
        (corpus / "safety").mkdir(parents=True)
        (corpus / "rip.md").write_text(markdown, encoding="utf-8")
        (corpus / "safety" / "jelly.md").write_text(
            "# Jellyfish\nSource: https://example.test/jelly\n\nA sting needs seawater, not urine.\n",
            encoding="utf-8",
        )
        (corpus / "skip.txt").write_text("not a note", encoding="utf-8")
        first = digest(corpus)
        loaded = load_corpus(corpus)
        ok(len(loaded) == 2 and sum(1 for c in loaded if c.safety) == 1, "safety is marked")
        (corpus / "rip.md").write_text(markdown + "\nAnother fact.\n", encoding="utf-8")
        ok(first != digest(corpus), "the digest follows content")

        embedder = HashingEmbedder()
        json_path = root / "index.json"
        json_store = JsonStore(json_path, model=embedder.model)
        info = index_corpus(corpus, json_store, embedder)
        ok(info["chunks"] == 2 and info["dim"] == 256, "the JSON index holds every chunk")
        top = json_store.search(embedder.embed_query("rip current beach"), 1)[0][0]
        ok(top.source == "https://example.test/rip", "cosine finds the right note")
        ok(json_store.lexical("jellyfish sting", 1)[0][0].title == "Jellyfish", "lexical finds it")
        ok(
            len(json_store.hybrid("jellyfish sting", embedder.embed_query("jellyfish"), 2)) == 2,
            "hybrid fuses both halves",
        )
        ok(json_store.stats()["chunks"] == 2, "stats counts the chunks")

        sqlite_path = root / "index.sqlite"
        sqlite_store = SqliteStore(sqlite_path, model=embedder.model)
        index_corpus(corpus, sqlite_store, embedder)
        ok(sqlite_store.stats()["fts"], "FTS5 is available")
        ok(
            sqlite_store.search(embedder.embed_query("rip current"), 1)[0][0].source.endswith(
                "/rip"
            ),
            "SQLite cosine finds the right note",
        )
        ok(sqlite_store.lexical("jellyfish", 1)[0][0].title == "Jellyfish", "SQLite FTS finds it")
        ok(
            len(sqlite_store.hybrid("rip current", embedder.embed_query("rip"), 3)) >= 1,
            "SQLite hybrid returns a fused ranking",
        )
        ok(sqlite_store.stats()["chunks"] == 2, "SQLite stats counts the chunks")

        golden = root / "golden.json"
        golden.write_text(
            json.dumps(
                {
                    "questions": [
                        {
                            "id": "rip",
                            "question": "rip current beach",
                            "source": "https://example.test/rip",
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        report = evaluate(json_store, embedder, load_golden(golden), 2, "vector")
        ok(report["recall"] == 1.0 and report["mrr"] == 1.0, "eval scores a hit")

        ok(
            rrf([["a", "b"], ["b", "c"]], 2) == ["b", "a"],
            "RRF ranks the item both lists agree on first",
        )
    print("rag self-test: " + ("ok" if not fails else f"{fails} failure(s)"))
    return 1 if fails else 0


def parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--store", type=Path, default=DEFAULT_STORE)
    common.add_argument("--corpus", type=Path, default=default_corpus())
    common.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    common.add_argument("--ollama-url", default=DEFAULT_OLLAMA)
    common.add_argument("--batch", type=int, default=16)
    common.add_argument(
        "--offline",
        action="store_true",
        help="the deterministic hashing embedder; a smoke test, not a quality option",
    )
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--self-test", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    index = sub.add_parser("index", parents=[common], help="build or rebuild the index")
    index.add_argument("--vec", action="store_true", help="also write a sqlite-vec table")
    index.set_defaults(func=cmd_index)
    query = sub.add_parser("query", parents=[common], help="retrieve passages for a question")
    query.add_argument("question")
    query.add_argument("-k", type=int, default=4)
    query.add_argument("--mode", choices=("vector", "lexical", "hybrid"), default="vector")
    query.add_argument("--hybrid", action="store_const", const="hybrid", dest="mode")
    query.add_argument(
        "--min-score",
        type=float,
        default=0.0,
        help="drop vector/hybrid hits below this cosine; below it, the caller should refuse",
    )
    query.add_argument("--json", action="store_true")
    query.set_defaults(func=cmd_query)
    stats = sub.add_parser("stats", parents=[common], help="what the index holds")
    stats.set_defaults(func=cmd_stats)
    ev = sub.add_parser("eval", parents=[common], help="score a golden set")
    ev.add_argument("--golden", type=Path, default=GOLDEN)
    ev.add_argument("-k", type=int, default=4)
    ev.add_argument("--mode", choices=("vector", "lexical", "hybrid"), default="hybrid")
    ev.add_argument("--min-recall", type=float, default=0.0)
    ev.add_argument("--json", action="store_true")
    ev.set_defaults(func=cmd_eval)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = parser()
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    if not getattr(args, "cmd", None):
        ap.print_help()
        return 2
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
