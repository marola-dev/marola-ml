"""package: one marola-gpt release, ready to publish, from a trained LoRA adapter.

    python3 sea/package.py --version 0.1.0 [--adapter sea/out-marola-gpt]
    python3 sea/package.py --self-test

Writes sea/release/marola-gpt-<version>/:
  adapter_config.json, adapter_model.safetensors   the LoRA adapter (sea/finetune_tucano.py)
  LICENSE      Apache-2.0, Tucano-2b4's own (sea/LICENSE-Tucano-2b4), which the weights carry
  README.md    the model card: the base, how it was changed, its numbers, its licence, credits
  CHECKSUMS    sha256 of every other file, sha256sum's format
The provenance it states is read, never typed: the base and its revision, the training numbers
(the adapter's train_state.json), the corpus tag and content digest, and this repository's commit.
A release whose adapter was trained on a different corpus tree than the one fetched now is refused,
because the card would otherwise name notes the weights never saw. Standard library only.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEA = ROOT / "sea"
sys.path.insert(0, str(SEA))
from corpus import default_dir  # noqa: E402
from corpus import facts as corpus_facts  # noqa: E402
from inkling import BASE as INKLING_BASE  # noqa: E402
from muse_glimmer import BASE as MUSE_BASE  # noqa: E402

ADAPTER = SEA / "out-marola-gpt"
LICENCE = SEA / "LICENSE-Tucano-2b4"
MUSE_LICENCE = SEA / "LICENSE-Muse-Glimmer-1.5"
NAME = "marola-gpt"
WEIGHTS = ("adapter_config.json", "adapter_model.safetensors")


def repo_commit() -> str:
    r = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True
    )
    return r.stdout.strip() or "unknown"


def card(version: str, f: dict) -> str:
    sha = f.get("corpus_sha256", "not recorded")[:12]
    stopped = f.get("stopped_at", 0)
    trained = f"{f['steps']} steps" + (f" (early stop at {stopped})" if stopped else "")
    if f["base"] == MUSE_BASE:
        credits = "Meta for Muse Glimmer 1.5 and Unsloth for the 4-bit checkpoint."
        usage = f'Install the Muse Glimmer CUDA environment from marola-ml, then run `just marola-gpt-ask "A água-viva" --version {version}`.'
    elif f["base"] == INKLING_BASE:
        credits = "Thinking Machines Lab for Inkling 2 Mini and Unsloth for the 4-bit checkpoint."
        usage = f'Install the Inkling CUDA environment from marola-ml, then run `just marola-gpt-ask "A água-viva" --version {version}`.'
    else:
        credits = "Nicholas Kluge Corrêa, Aniket Sen, Sophia Falk and Shiza Fatimah for Tucano-2b4."
        usage = f'Run `just marola-gpt-ask "A água-viva" --version {version}` in marola-ml.'
    return f"""---
license: apache-2.0
language: [pt]
base_model: {f["base"]}
library_name: peft
tags: [marola, lora, portuguese, educational]
---

# {NAME} {version}

marola's language model: a LoRA adapter on [{f["base"]}](https://huggingface.co/{f["base"]})
(revision `{f["base_revision"][:12]}`), trained on marola's corpus of sourced ocean and
marine-safety notes. It continues text, mostly in Portuguese; it is not an assistant, and its text
is not advice about the sea.

| | |
|---|---|
| Base | {f["base"]} at `{f["base_revision"]}` (Apache-2.0), unchanged |
| Change | LoRA r={f["lora"]["r"]}, alpha={f["lora"]["lora_alpha"]} on {", ".join(f["lora"]["target_modules"])}: {f["trainable_params"]:,} trainable parameters |
| Training data | marola-corpus {f["corpus_version"]} (`{sha}`): {f["corpus_files"]:,} notes, {f["tokens"]:,} tokens, blocks of {f["block"]} |
| Trained | {trained} on {"a GPU" if f.get("device") == "cuda" else "a CPU"}; best validation loss {f["best_val_loss"]:.4f} at step {f["best_step"]} |
| Code | marola-dev/marola-ml at `{f["repo_commit"]}` (`sea/finetune_tucano.py`) |

## Use it

{usage}

## Licence

The adapter is distributed under Apache License 2.0 (`LICENSE`).

**Modified by marola.dev:** this release contains the LoRA adapter trained on marola's corpus.
Download the base weights from {f["base"]}. The training code is MIT.

## Credits

{credits}
Andrej Karpathy, for nanoGPT, which marola-gpt 0.0.x was trained with.
"""


def checksums(files: list[Path]) -> str:
    return "".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in sorted(files)
    )


def write(out: Path, version: str, adapter: Path, facts: dict) -> list[Path]:
    missing = [n for n in WEIGHTS if not (adapter / n).exists()]
    if missing:
        raise SystemExit(f"package: {adapter} has no {', '.join(missing)}: train it first")
    out.mkdir(parents=True, exist_ok=True)
    for n in WEIGHTS:
        shutil.copyfile(adapter / n, out / n)
    licence = MUSE_LICENCE if facts["base"] == MUSE_BASE else LICENCE
    shutil.copyfile(licence, out / "LICENSE")
    (out / "README.md").write_text(card(version, facts), encoding="utf-8")
    files = [out / n for n in (*WEIGHTS, "LICENSE", "README.md")]
    (out / "CHECKSUMS").write_text(checksums(files), encoding="utf-8")
    return files + [out / "CHECKSUMS"]


def self_test() -> int:
    fails = 0

    def ok(cond: bool, label: str) -> None:
        nonlocal fails
        print(f"  {'ok  ' if cond else 'FAIL'} {label}")
        fails += 0 if cond else 1

    ok(
        LICENCE.read_text(encoding="utf-8").lstrip().startswith("Apache License"),
        "the release carries Tucano's Apache-2.0 licence",
    )
    facts = {
        "base": "TucanoBR/Tucano-2b4",
        "base_revision": "b8def49a1931508a7cedc1f3fd6ff163515b0983",
        "lora": {"r": 8, "lora_alpha": 16, "target_modules": ["q_proj", "v_proj"]},
        "trainable_params": 1597440,
        "tokens": 5005,
        "block": 128,
        "steps": 200,
        "stopped_at": 175,
        "best_step": 150,
        "best_val_loss": 2.5,
        "corpus_version": "v0.1.0",
        "corpus_sha256": "a" * 64,
        "corpus_files": 18,
        "repo_commit": "abc",
    }
    c = card("0.1.0", facts)
    ok(
        "license: apache-2.0" in c and "base_model: TucanoBR/Tucano-2b4" in c,
        "the card's front matter names the licence and the base",
    )
    muse_facts = {**facts, "base": MUSE_BASE}
    muse = card("0.3.0", muse_facts)
    ok("Meta" in muse and "Muse Glimmer CUDA environment" in muse, "Muse Glimmer release credits")
    ok("Modified by marola.dev" in c, "the card states the change, as Apache-2.0 asks")
    ok(
        "best validation loss 2.5000 at step 150" in c
        and "marola-corpus v0.1.0" in c
        and "a" * 12 in c
        and "early stop at 175" in c,
        "the card's numbers, corpus digest and early stop are the training's",
    )
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        (t / "ad").mkdir()
        try:
            write(t / "rel", "0.1.0", t / "ad", facts)
            ok(False, "an untrained adapter is refused")
        except SystemExit:
            ok(True, "an untrained adapter is refused")
        for n in WEIGHTS:
            (t / "ad" / n).write_bytes(n.encode())
        files = write(t / "rel", "0.1.0", t / "ad", facts)
        ok(
            sorted(p.name for p in files)
            == sorted([*WEIGHTS, "LICENSE", "README.md", "CHECKSUMS"]),
            "the release has its five files",
        )
        sums = (t / "rel" / "CHECKSUMS").read_text(encoding="utf-8")
        ok(
            hashlib.sha256(b"adapter_model.safetensors").hexdigest() in sums,
            "CHECKSUMS holds each file's sha256",
        )
        write(t / "muse", "0.3.0", t / "ad", muse_facts)
        ok(
            (t / "muse" / "LICENSE").read_bytes() == MUSE_LICENCE.read_bytes(),
            "Muse Glimmer packages carry the upstream licence",
        )
    print("package self-test: " + ("ok" if not fails else f"{fails} failure(s)"))
    return 1 if fails else 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--version")
    ap.add_argument("--adapter", type=Path, default=ADAPTER)
    ap.add_argument("--corpus", type=Path, default=default_dir())
    ap.add_argument(
        "--allow-corpus-drift",
        action="store_true",
        help="package an adapter trained on a different corpus tree than the one fetched",
    )
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not a.version:
        ap.error("--version X.Y.Z is required")
    facts = json.loads((a.adapter / "train_state.json").read_text(encoding="utf-8"))
    current = corpus_facts(a.corpus)
    trained = facts.get("corpus_sha256")
    if trained and trained != current["corpus_sha256"] and not a.allow_corpus_drift:
        raise SystemExit(
            f"package: {a.adapter} was trained on {facts.get('corpus_version')} "
            f"({trained[:12]}), but {a.corpus} is {current['corpus_version']} "
            f"({current['corpus_sha256'][:12]}); fetch the pinned corpus, retrain, or pass "
            "--allow-corpus-drift"
        )
    facts.update(current)
    facts["repo_commit"] = repo_commit()
    out = SEA / "release" / f"{NAME}-{a.version}"
    files = write(out, a.version, a.adapter, facts)
    print(
        f"package: {NAME} {a.version}: LoRA on {facts['base']}, best val loss "
        f"{facts['best_val_loss']:.4f}, corpus {facts['corpus_version']} "
        f"({facts['corpus_sha256'][:12]}) -> {out} ({len(files)} files)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
