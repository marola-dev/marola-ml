"""ask: query local Mistral 5 Nano or run a marola-gpt adapter.

    python3 sea/ask.py "O que causa as marés?"               # Mistral 5 Nano via llama-server
    python3 sea/ask.py "A água-viva" --version 0.1.0 --tokens 120 --temperature 0.8 --seed 1
    python3 sea/ask.py "A água-viva" --adapter sea/out-marola-gpt   # a local adapter, not a release
    python3 sea/ask.py "o que é uma corrente de retorno?" --rag-store .tmp/rag.sqlite
    python3 sea/ask.py --self-test

For a versioned adapter, the CLI downloads the tag, verifies CHECKSUMS, and loads
the base named in the adapter configuration. Muse Glimmer and Inkling use
their respective CUDA environments. The older Tucano adapters also run on CPU using
sea/requirements.txt. Hugging Face caches the downloaded files in HF_HOME.
"""

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from finetune_tucano import BASE, BASE_REVISION, dtype_for, pick_device  # noqa: E402
from mistral_nano import URL as NANO_URL  # noqa: E402
from mistral_nano import generate as generate_nano  # noqa: E402
from publish_hf import FILES, REPO, verify  # noqa: E402

INSTRUCTIONS = {
    "pt": "Responda só com base nos trechos abaixo. Se não houver resposta, diga que não encontrou.",
    "en": "Answer only from the passages below. If they do not contain the answer, say so.",
}
QUESTION = {"pt": "Pergunta", "en": "Question"}


def build_prompt(question: str, passages: list, lang: str = "pt") -> str:
    """The completion prompt: numbered, cited passages, then a marker the model continues."""
    if not question.strip():
        raise SystemExit("ask: give a question to answer")
    if not passages:
        return question
    if lang not in INSTRUCTIONS:
        raise SystemExit("ask: --lang must be pt or en")
    blocks = []
    for number, passage in enumerate(passages, start=1):
        title = getattr(passage, "title", "") or getattr(passage, "docTitle", "")
        source = getattr(passage, "source", "")
        text = getattr(passage, "text", "")
        blocks.append(f"[{number}] {title}\n{source}\n{text}")
    return (
        f"{INSTRUCTIONS[lang]}\n\nTrechos:\n\n"
        + "\n\n".join(blocks)
        + f"\n\n{QUESTION[lang]}: {question}\n\n### Resposta:\n"
    )


def retrieve(store_path: Path, question: str, k: int, embed_model: str, ollama_url: str) -> list:
    """Passages from the RAG index; a model mismatch is refused rather than answered as noise."""
    from rag.embed import OllamaEmbedder
    from rag.store import open_store

    store = open_store(store_path)
    store.load()
    embedder = OllamaEmbedder(ollama_url, embed_model)
    if store.model and store.model != embedder.model:
        raise SystemExit(f"ask: {store_path} was indexed with {store.model}, not {embedder.model}")
    hits = store.hybrid(question, embedder.embed_query(question), k)
    return [record for record, _ in hits]


def latest(tags: list[str]) -> str | None:
    """The highest X.Y.Z among tags named vX.Y.Z, or None."""
    versions = [t[1:] for t in tags if re.fullmatch(r"v\d+\.\d+\.\d+", t)]
    return max(versions, key=lambda v: tuple(int(x) for x in v.split(".")), default=None)


def download(repo: str, version: str | None) -> tuple[Path, str]:
    if version is not None and version.startswith("0.0."):
        raise SystemExit(f"ask: {version} is a nanoGPT release (0.0.x); this reads 0.1.0 and later")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    from huggingface_hub import HfApi, snapshot_download

    if version is None:
        version = latest([t.name for t in HfApi().list_repo_refs(repo).tags])
        if version is None:
            raise SystemExit(f"ask: {repo} has no vX.Y.Z tag yet")
        if version.startswith("0.0."):
            raise SystemExit(f"ask: {repo}'s latest release, {version}, is a nanoGPT one (0.0.x)")
    path = Path(snapshot_download(repo_id=repo, revision=f"v{version}", allow_patterns=list(FILES)))
    errors = verify(path)
    if errors:
        raise SystemExit(f"ask: {repo} v{version}: " + "; ".join(errors))
    return path, version


def generate(
    adapter: Path,
    prompt: str,
    tokens: int,
    temperature: float,
    top_k: int,
    seed: int,
    device: str = "auto",
) -> str:
    if not prompt:
        raise SystemExit("ask: give a prompt to continue")
    from inkling import BASE as inkling_base
    from inkling import REVISION as inkling_revision
    from inkling import load as load_inkling
    from muse_glimmer import BASE as muse_base
    from muse_glimmer import REVISION as muse_revision
    from muse_glimmer import load as load_muse

    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    base_name = config.get("base_model_name_or_path")
    if base_name in (muse_base, inkling_base):
        revision, load = (
            (muse_revision, load_muse)
            if base_name == muse_base
            else (inkling_revision, load_inkling)
        )
        if config.get("revision") != revision:
            raise SystemExit(f"ask: unsupported base revision for {base_name}")
        if device == "cpu":
            raise SystemExit(f"ask: {base_name} inference requires CUDA")
        from unsloth import FastModel  # isort: skip
        import torch
        from peft import PeftModel

        device = pick_device("cuda", torch.cuda.is_available())
        base, processor = load(2048)
        model = PeftModel.from_pretrained(base, str(adapter))
        FastModel.for_inference(model)
        tok = getattr(processor, "tokenizer", processor)
    elif base_name == BASE:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(BASE, revision=BASE_REVISION)
        device = pick_device(device, torch.cuda.is_available())
        base = AutoModelForCausalLM.from_pretrained(
            BASE, revision=BASE_REVISION, dtype=dtype_for(device)
        )
        model = PeftModel.from_pretrained(base, str(adapter)).to(device).eval()
    else:
        raise SystemExit(f"ask: unsupported adapter base {base_name!r}")
    print(f"ask: {base_name} on {device}", file=sys.stderr)
    torch.manual_seed(seed)
    ids = tok(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **ids,
            max_new_tokens=tokens,
            do_sample=temperature > 0,
            temperature=temperature,
            top_k=top_k,
            repetition_penalty=1.2,  # Tucano's card's own setting; without it short prompts loop
            pad_token_id=tok.eos_token_id,
        )
    return tok.decode(out[0], skip_special_tokens=True)


def self_test() -> int:
    fails = 0

    def ok(cond: bool, label: str) -> None:
        nonlocal fails
        print(f"  {'ok  ' if cond else 'FAIL'} {label}")
        fails += 0 if cond else 1

    ok(
        latest(["v0.0.1", "v0.0.10", "v0.0.2", "main"]) == "0.0.10",
        "the latest tag is by number, not by text",
    )
    ok(latest(["main", "marola-gpt-v0.0.1"]) is None, "only vX.Y.Z tags count")
    try:
        download(REPO, "0.0.1")
        ok(False, "a nanoGPT release is refused before any download")
    except SystemExit as e:
        ok("nanoGPT" in str(e), "a nanoGPT release is refused before any download")
    try:
        generate(Path("."), "", 1, 1.0, 1, 1)
        ok(False, "an empty prompt is refused")
    except SystemExit:
        ok(True, "an empty prompt is refused")
    with tempfile.TemporaryDirectory() as tmp:
        ok(verify(Path(tmp)) != [], "a download missing its files is refused before loading")
    from inkling import BASE as inkling_base
    from inkling import REVISION as inkling_revision
    from muse_glimmer import BASE as muse_base
    from muse_glimmer import REVISION as muse_revision

    with tempfile.TemporaryDirectory() as tmp:
        adapter = Path(tmp)
        for base, revision in ((muse_base, muse_revision), (inkling_base, inkling_revision)):
            for pin, expected_error in (
                (revision, "requires CUDA"),
                ("main", "unsupported base revision"),
            ):
                (adapter / "adapter_config.json").write_text(
                    json.dumps({"base_model_name_or_path": base, "revision": pin}),
                    encoding="utf-8",
                )
                try:
                    generate(adapter, "A água-viva", 1, 1.0, 1, 1, device="cpu")
                    ok(False, f"{base}: {expected_error}")
                except SystemExit as e:
                    ok(expected_error in str(e) and base in str(e), f"{base}: {expected_error}")
    from unittest.mock import patch

    def nano_reply(request, timeout):
        import io

        payload = json.loads(request.data)
        ok(request.full_url == f"{NANO_URL}/v1/chat/completions", "Nano uses the local chat API")
        ok(payload["model"] == "marola-mistral-nano", "Nano targets the configured model alias")
        ok(payload["max_tokens"] == 12 and payload["seed"] == 7, "Nano uses CLI decoding settings")
        return io.BytesIO(
            b'{"model":"marola-mistral-nano","choices":[{"message":{"content":"A mare."}}]}'
        )

    with patch("mistral_nano.urllib.request.urlopen", side_effect=nano_reply):
        ok(
            generate_nano("O que causa as mares?", 12, 0.0, 50, 7) == "A mare.",
            "Nano returns the final reply",
        )

    from types import SimpleNamespace

    passage = SimpleNamespace(title="Rip currents", source="https://x.test/rip", text="A rip.")
    plain = build_prompt("o que é?", [])
    ok(plain == "o que é?", "with no passage the prompt is the question alone")
    prompt = build_prompt("o que é?", [passage])
    ok(
        "[1] Rip currents" in prompt
        and "https://x.test/rip" in prompt
        and prompt.endswith("### Resposta:\n"),
        "a retrieved passage is numbered, cited and ends at the answer marker",
    )
    ok("Question:" in build_prompt("what?", [passage], "en"), "--lang en uses the English scaffold")
    print("ask self-test: " + ("ok" if not fails else f"{fails} failure(s)"))
    return 1 if fails else 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("prompt", nargs="?")
    ap.add_argument("--version", help="published marola-gpt adapter version, X.Y.Z")
    ap.add_argument(
        "--repo",
        help="Hugging Face adapter repository; selects the latest tag if no version is given",
    )
    ap.add_argument("--nano-url", default=NANO_URL, help="Mistral 5 Nano llama-server URL")
    ap.add_argument("--adapter", type=Path, help="a local adapter directory instead of a release")
    ap.add_argument(
        "--tokens", type=int, help="output token budget (default: 256 for Nano, 120 for adapters)"
    )
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="auto", help="auto (a CUDA GPU if any), cpu or cuda")
    ap.add_argument(
        "--rag-store", type=Path, help="a rag index; retrieve passages before prompting"
    )
    ap.add_argument("--rag-k", type=int, default=4)
    ap.add_argument("--embed-model", default="nomic-embed-text")
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--lang", choices=("pt", "en"), default="pt")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if a.prompt is None:
        ap.error('give a prompt: python3 sea/ask.py "A água-viva"')
    use_adapter = a.adapter is not None or a.version is not None or a.repo is not None
    if a.tokens is not None and a.tokens < 1:
        ap.error("--tokens must be positive")
    tokens = a.tokens if a.tokens is not None else (120 if use_adapter else 256)
    if not use_adapter and a.device != "auto":
        ap.error("set CPU/GPU placement in llama-server for Mistral 5 Nano")
    prompt = a.prompt
    if a.rag_store:
        passages = retrieve(a.rag_store, a.prompt, a.rag_k, a.embed_model, a.ollama_url)
        for passage in passages:
            print(f"ask: source {passage.source or '—'}", file=sys.stderr)
        prompt = build_prompt(a.prompt, passages, a.lang)
    if not use_adapter:
        print(generate_nano(prompt, tokens, a.temperature, a.top_k, a.seed, a.nano_url))
        return 0
    if a.adapter:
        adapter, label = a.adapter, str(a.adapter)
    else:
        repo = a.repo or REPO
        adapter, version = download(repo, a.version)
        label = f"{version} from huggingface.co/{repo}"
    print(f"ask: marola-gpt {label}", file=sys.stderr)
    print(generate(adapter, prompt, tokens, a.temperature, a.top_k, a.seed, a.device))
    return 0


if __name__ == "__main__":
    sys.exit(main())
