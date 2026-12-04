"""finetune_tucano: marola-gpt as a LoRA adapter on TucanoBR/Tucano-2b4, trained on marola's corpus.

    python3 sea/finetune_tucano.py [--steps 200] [--out sea/out-marola-gpt]
    python3 sea/finetune_tucano.py --self-test

The base is downloaded from Hugging Face at BASE_REVISION into its own cache and never changed:
only a LoRA adapter on the attention projections is trained, so it fits a GitHub-hosted CPU
runner (4 cores, 16 GB); --device picks a CUDA GPU when there is one (pick_device). The pinned corpus (`just corpus-fetch`, read through
`sea/corpus.py`) is tokenized with Tucano's tokenizer and cut into blocks of --block tokens; every
tenth block is held out for validation. The adapter with the lowest validation loss is kept in
--out, with train_state.json beside it (sea/package.py reads both). --patience stops after that
many evaluations without an improvement: the first run's loss rose after step 75 because a corpus
this small is memorised, and the flag keeps that run from overwriting a better adapter.
Needs torch, transformers and peft (sea/requirements.txt); the self-test needs none of them.
"""

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from corpus import facts as corpus_facts  # noqa: E402
from prepare_corpus import CORPUS, read_corpus  # noqa: E402

# Apache-2.0 (sea/LICENSE-Tucano-2b4). The revision is pinned so a release names the exact base.
BASE = "TucanoBR/Tucano-2b4"
BASE_REVISION = "b8def49a1931508a7cedc1f3fd6ff163515b0983"
OUT = HERE / "out-marola-gpt"
LORA = {"r": 8, "lora_alpha": 16, "lora_dropout": 0.05, "target_modules": ["q_proj", "v_proj"]}


def blocks(ids: list[int], size: int) -> tuple[list[list[int]], list[list[int]]]:
    """The token ids cut into full blocks; every tenth block (the 10th, 20th, ...) is validation."""
    chunks = [ids[i : i + size] for i in range(0, len(ids) - size + 1, size)]
    if len(chunks) < 2:
        raise SystemExit(f"finetune_tucano: {len(ids)} tokens make fewer than two blocks of {size}")
    held = set(range(9, len(chunks), 10))
    if not held:
        held = {len(chunks) - 1}
    val = [c for i, c in enumerate(chunks) if i in held]
    train = [c for i, c in enumerate(chunks) if i not in held]
    return train, val


def stalled(patience: int, since_best: int) -> bool:
    """Whether --patience says this run has stopped improving; 0 keeps training to the last step."""
    return patience > 0 and since_best >= patience


def pick_device(want: str, cuda: bool) -> str:
    """auto is cuda when a CUDA GPU is visible, else cpu; cuda without one is refused by name."""
    if want not in ("auto", "cpu", "cuda"):
        raise SystemExit(f"--device must be auto, cpu or cuda, not {want!r}")
    if want == "cuda" and not cuda:
        raise SystemExit(
            "--device cuda: torch sees no CUDA GPU (a CPU-only torch, or no driver); "
            "install torch from download.pytorch.org/whl/cu128, or use --device cpu"
        )
    return "cuda" if want == "auto" and cuda else ("cpu" if want == "auto" else want)


def dtype_for(device: str):
    """bf16, as Tucano was trained; float16 on a GPU older than Ampere, which has no bf16."""
    import torch

    if device == "cuda" and not torch.cuda.is_bf16_supported():
        return torch.float16
    return torch.bfloat16


def train(
    steps: int,
    block: int,
    lr: float,
    eval_every: int,
    out: Path,
    corpus: Path,
    device: str,
    seed: int = 1337,
    patience: int = 3,
    grad_clip: float = 1.0,
) -> dict:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    provenance = corpus_facts(corpus)
    tok = AutoTokenizer.from_pretrained(BASE, revision=BASE_REVISION)
    ids = tok(read_corpus(corpus), add_special_tokens=False)["input_ids"]
    tr, va = blocks(ids, block)
    device = pick_device(device, torch.cuda.is_available())
    model = AutoModelForCausalLM.from_pretrained(
        BASE, revision=BASE_REVISION, dtype=dtype_for(device)
    )
    model = model.to(device)
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **LORA))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)

    def loss_of(batch: list[list[int]]) -> torch.Tensor:
        x = torch.tensor(batch, device=device)
        return model(input_ids=x, labels=x).loss

    def val_loss() -> float:
        model.eval()
        with torch.no_grad():
            v = sum(loss_of([b]).item() for b in va) / len(va)
        model.train()
        return v

    best, best_step, stale, stopped_at, t0 = val_loss(), 0, 0, 0, time.time()
    print(
        f"finetune_tucano: marola-corpus {provenance['corpus_version']} "
        f"({provenance['corpus_sha256'][:12]}), {len(ids)} tokens, "
        f"{len(tr)}+{len(va)} blocks of {block}, {trainable:,} trainable, on {device}; "
        f"step 0 val {best:.4f}",
        file=sys.stderr,
    )
    model.train()
    for step in range(1, steps + 1):
        loss = loss_of([tr[(step - 1) % len(tr)]])
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], grad_clip
            )
        opt.step()
        opt.zero_grad()
        if step % eval_every == 0 or step == steps:
            v = val_loss()
            print(
                f"  step {step}: train {loss.item():.4f}, val {v:.4f} ({time.time() - t0:.0f}s)",
                file=sys.stderr,
            )
            if v < best:
                best, best_step, stale = v, step, 0
                model.save_pretrained(out)
            else:
                stale += 1
                if stalled(patience, stale):
                    stopped_at = step
                    print(
                        f"  early stop at {step}: {stale} evaluations without improvement "
                        f"(best {best:.4f} at {best_step})",
                        file=sys.stderr,
                    )
                    break
    if best_step == 0:
        model.save_pretrained(out)  # no step beat the base; the release still needs an adapter
    state = {
        "base": BASE,
        "base_revision": BASE_REVISION,
        "lora": LORA,
        "steps": steps,
        "stopped_at": stopped_at,
        "best_step": best_step,
        "best_val_loss": round(best, 4),
        "tokens": len(ids),
        "block": block,
        "eval_every": eval_every,
        "lr": lr,
        "seed": seed,
        "patience": patience,
        "grad_clip": grad_clip,
        "trainable_params": trainable,
        "device": device,
        "seconds": round(time.time() - t0),
        **provenance,
    }
    (out / "train_state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    return state


def self_test() -> int:
    fails = 0

    def ok(cond: bool, label: str) -> None:
        nonlocal fails
        print(f"  {'ok  ' if cond else 'FAIL'} {label}")
        fails += 0 if cond else 1

    tr, va = blocks(list(range(205)), 10)
    ok(len(tr) + len(va) == 20 and all(len(b) == 10 for b in tr + va), "only full blocks are kept")
    ok(va == [list(range(90, 100)), list(range(190, 200))], "every tenth block is validation")
    ok(not any(b in tr for b in va), "no block is in both splits")
    tr, va = blocks(list(range(30)), 10)
    ok(len(va) == 1 and va[0] not in tr, "a short corpus still holds one block out")
    tr, va = blocks(list(range(25)), 10)
    ok(
        va == [list(range(10, 20))] and tr == [list(range(0, 10))],
        "a corpus too short for the tenth block holds the last one out",
    )
    ok(not stalled(3, 2) and stalled(3, 3) and not stalled(0, 99), "patience stops only after N")
    try:
        blocks(list(range(15)), 10)
        ok(False, "fewer than two blocks is refused")
    except SystemExit:
        ok(True, "fewer than two blocks is refused")
    ok(len(BASE_REVISION) == 40, "the base is pinned to a commit")
    ok(pick_device("auto", True) == "cuda", "auto takes the GPU when there is one")
    ok(pick_device("auto", False) == "cpu", "auto falls back to the CPU")
    ok(pick_device("cpu", True) == "cpu", "cpu stays on the CPU even with a GPU")
    for want, cuda, label in (
        ("cuda", False, "cuda without a GPU is refused"),
        ("mps", True, "an unknown device is refused"),
    ):
        try:
            pick_device(want, cuda)
            ok(False, label)
        except SystemExit:
            ok(True, label)
    print("finetune_tucano self-test: " + ("ok" if not fails else f"{fails} failure(s)"))
    return 1 if fails else 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--block", type=int, default=128, help="tokens per training block")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--corpus", type=Path, default=CORPUS)
    ap.add_argument("--device", default="auto", help="auto (a CUDA GPU if any), cpu or cuda")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--patience", type=int, default=3, help="evals without improvement; 0 disables")
    ap.add_argument("--grad-clip", type=float, default=1.0, help="max grad norm; 0 disables")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    s = train(
        a.steps,
        a.block,
        a.lr,
        a.eval_every,
        a.out,
        a.corpus,
        a.device,
        a.seed,
        a.patience,
        a.grad_clip,
    )
    print(
        f"finetune_tucano: best val loss {s['best_val_loss']} at step {s['best_step']} "
        f"of {s['steps']} ({s['seconds']}s) -> {a.out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
