"""Train a text-only Muse Glimmer 1.5 QLoRA adapter on the pinned marola corpus.

The original Tucano base constants are retained for older releases in ask.py.
The trainer keeps the existing corpus split and validation-based checkpoint selection.
Install the CUDA dependencies with sea/install-muse-glimmer.sh.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from corpus import facts as corpus_facts  # noqa: E402
from eval_ocean import template  # noqa: E402
from prepare_corpus import CORPUS, read_corpus  # noqa: E402

# Apache-2.0 (sea/LICENSE-Tucano-2b4). The revision is pinned so a release names the exact base.
BASE = "TucanoBR/Tucano-2b4"
BASE_REVISION = "b8def49a1931508a7cedc1f3fd6ff163515b0983"
OUT = HERE / "out-marola-gpt"
LORA = {"r": 8, "lora_alpha": 16, "lora_dropout": 0, "target_modules": ["q_proj", "v_proj"]}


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


def qa_tokens(tokenizer, question: str, answer: str, block: int) -> tuple[list[int], list[int]]:
    prompt = template(tokenizer, question)
    conversation = template(tokenizer, question, answer)
    prefix = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    ids = tokenizer(conversation, add_special_tokens=False)["input_ids"]
    if ids[: len(prefix)] != prefix or not len(prefix) < len(ids) <= block:
        raise ValueError(f"QA answer cannot be isolated within a {block}-token block: {question}")
    return ids, [-100] * len(prefix) + ids[len(prefix) :]


def qa_batches(tokenizer, dataset: Path, corpus: Path, block: int):
    raw = dataset.read_bytes()
    splits = {"train": [], "validation": []}
    seen = set()
    for row in json.loads(raw):
        question = row["question"].strip()
        answer = row["answer"].strip()
        source = (corpus / row["corpus_file"]).resolve()
        if not question or not answer or question.casefold() in seen:
            raise ValueError(f"empty or repeated QA example: {question!r}")
        if not source.is_relative_to(corpus.resolve()) or not source.is_file():
            raise ValueError(f"missing corpus source for {question!r}: {row['corpus_file']}")
        seen.add(question.casefold())
        splits[row["split"]].append(qa_tokens(tokenizer, question, answer, block))
    if not all(splits.values()):
        raise ValueError("QA training and validation splits must both be nonempty")
    for split in splits.values():
        for ids, labels in split:
            missing = block - len(ids)
            ids.extend([tokenizer.pad_token_id] * missing)
            labels.extend([-100] * missing)
    return splits["train"], splits["validation"], hashlib.sha256(raw).hexdigest()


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
    qa: Path | None = None,
) -> dict:
    from unsloth import FastModel  # isort: skip
    import torch
    from bitsandbytes.optim import AdamW8bit
    from muse_glimmer import BASE as muse_base
    from muse_glimmer import REVISION as muse_revision
    from muse_glimmer import load

    device = pick_device(device, torch.cuda.is_available())
    if device != "cuda":
        raise SystemExit("Muse Glimmer QLoRA requires a CUDA GPU")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    provenance = corpus_facts(corpus)
    model, processor = load(block)
    tok = getattr(processor, "tokenizer", processor)
    training = {}
    if qa is not None:
        tr, va, digest = qa_batches(tok, qa, corpus, block)
        token_count = sum(sum(label != -100 for label in labels) for _, labels in tr + va)
        revision = subprocess.run(
            ["git", "-C", str(corpus), "rev-parse", "HEAD"], capture_output=True, text=True
        )
        provenance["corpus_version"] = (
            revision.stdout.strip() if revision.returncode == 0 else "local"
        )
        training = {"objective": "assistant_completion", "qa_sha256": digest}
    else:
        ids = tok(read_corpus(corpus), add_special_tokens=False)["input_ids"]
        train_blocks, validation_blocks = blocks(ids, block)
        tr = [(tokens, tokens) for tokens in train_blocks]
        va = [(tokens, tokens) for tokens in validation_blocks]
        token_count = len(ids)
    model = FastModel.get_peft_model(
        model,
        r=LORA["r"],
        lora_alpha=LORA["lora_alpha"],
        lora_dropout=0,
        target_modules=LORA["target_modules"],
        finetune_vision_layers=False,
        finetune_mlp_modules=False,
        use_gradient_checkpointing="unsloth",
        random_state=seed,
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = AdamW8bit([p for p in model.parameters() if p.requires_grad], lr=lr)

    def loss_of(example: tuple[list[int], list[int]]) -> torch.Tensor:
        ids, labels = example
        x = torch.tensor([ids], device=device)
        y = torch.tensor([labels], device=device)
        mask = x.ne(tok.pad_token_id) if qa is not None else torch.ones_like(x)
        return model(input_ids=x, attention_mask=mask, labels=y, use_cache=False).loss

    def val_loss() -> float:
        model.eval()
        with torch.no_grad():
            v = sum(loss_of(b).item() for b in va) / len(va)
        model.train()
        return v

    best, best_step, stale, stopped_at, t0 = val_loss(), 0, 0, 0, time.time()
    print(
        f"finetune_tucano: marola-corpus {provenance['corpus_version']} "
        f"({provenance['corpus_sha256'][:12]}), {token_count} tokens, "
        f"{len(tr)}+{len(va)} blocks of {block}, {trainable:,} trainable, on {device}; "
        f"step 0 val {best:.4f}",
        file=sys.stderr,
    )
    model.train()
    for step in range(1, steps + 1):
        loss = loss_of(tr[(step - 1) % len(tr)])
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
    config_path = out / "adapter_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["base_model_name_or_path"] = muse_base
    config["revision"] = muse_revision
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    state = {
        "base": muse_base,
        "base_revision": muse_revision,
        "lora": LORA,
        "steps": steps,
        "stopped_at": stopped_at,
        "best_step": best_step,
        "best_val_loss": round(best, 4),
        "tokens": token_count,
        "block": block,
        "eval_every": eval_every,
        "lr": lr,
        "seed": seed,
        "patience": patience,
        "grad_clip": grad_clip,
        "trainable_params": trainable,
        "device": device,
        "seconds": round(time.time() - t0),
        "peak_cuda_gib": round(torch.cuda.max_memory_reserved() / 1024**3, 2),
        **provenance,
        **training,
    }
    (out / "train_state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    return state


def self_test() -> int:
    fails = 0

    def ok(cond: bool, label: str) -> None:
        nonlocal fails
        print(f"  {'ok  ' if cond else 'FAIL'} {label}")
        fails += 0 if cond else 1

    class Tokenizer:
        def apply_chat_template(self, conversation, **kwargs):
            return "prefix" if len(conversation) == 2 else "prefix answer"

        def __call__(self, text, **kwargs):
            return {"input_ids": [1, 2] if text == "prefix" else [1, 2, 3, 4]}

    ok(
        qa_tokens(Tokenizer(), "question", "answer", 4) == ([1, 2, 3, 4], [-100, -100, 3, 4]),
        "QA trains only the assistant continuation",
    )
    try:
        qa_tokens(Tokenizer(), "question", "answer", 3)
        ok(False, "QA refuses answers exceeding the block size")
    except ValueError:
        ok(True, "QA refuses answers exceeding the block size")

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
    ap.add_argument("--qa", type=Path, help="sourced chat QA JSON with train and validation splits")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if a.qa and (a.out == OUT or a.out.exists()):
        ap.error("--qa requires a new experiment directory via --out")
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
        a.qa,
    )
    print(
        f"finetune_tucano: best val loss {s['best_val_loss']} at step {s['best_step']} "
        f"of {s['steps']} ({s['seconds']}s, {s['peak_cuda_gib']} GiB peak CUDA reserved) -> {a.out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
