"""Compare Muse Glimmer adapters on the pinned Ocean Questions, with answer-level evidence."""

import argparse
import hashlib
import json
import statistics
import time
import unicodedata
from pathlib import Path

from muse_glimmer import BASE, REVISION

ROOT = Path(__file__).resolve().parents[1]
QUESTION_FILE = ROOT / ".tmp/resources/benchmark_questions.json"
SYSTEM = "Answer the ocean question accurately and concisely in the language of the question."
DATE = "2026-12-21"
RECIPIENT = " to=user<|message|>"


def fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if not unicodedata.category(ch).startswith("M")).lower()


def coverage(answer: str, keywords: list[str]) -> float:
    """Match the app's OceanBenchmark, including alternatives and accented text."""
    haystack = fold(answer)
    return (
        sum(any(fold(alt) in haystack for alt in group.split("|")) for group in keywords)
        / len(keywords)
        if keywords
        else 0.0
    )


def final_answer(completion: str) -> str:
    """Read the reply addressed to the user, excluding reasoning and role markers."""
    _, separator, answer = completion.rpartition(RECIPIENT)
    return answer.split("<|", 1)[0].strip() if separator else ""


def messages(question: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]


def template(tokenizer, question: str, answer: str | None = None) -> str:
    conversation = messages(question)
    if answer is not None:
        conversation.append({"role": "assistant", "content": answer})
    return tokenizer.apply_chat_template(
        conversation,
        tokenize=False,
        add_generation_prompt=answer is None,
        reasoning_effort="low",
        current_date=DATE,
    )


def questions_from(raw: bytes) -> list[dict]:
    questions = json.loads(raw)
    if not isinstance(questions, list) or not questions:
        raise ValueError("expected a nonempty question list")
    ids = set()
    for question in questions:
        name = question["id"]
        if not name or name in ids:
            raise ValueError(f"missing or duplicate question ID: {name!r}")
        if not question["question"].strip() or not isinstance(question["in_corpus"], bool):
            raise ValueError(f"invalid question: {name!r}")
        if not question["keywords"] or any(
            not alt.strip() for group in question["keywords"] for alt in group.split("|")
        ):
            raise ValueError(f"invalid keywords: {name!r}")
        ids.add(name)
    return questions


def evaluate(args: argparse.Namespace) -> dict:
    raw = args.questions.read_bytes()
    questions = questions_from(raw)
    if args.adapter and args.version:
        raise ValueError("choose either --adapter or --version")

    from unsloth import FastModel  # isort: skip
    import torch
    import transformers
    from ask import download
    from muse_glimmer import load
    from peft import PeftModel

    adapter = args.adapter
    source = "plain"
    if args.version:
        adapter, version = download(args.repo, args.version)
        source = f"{args.repo}@v{version}:{adapter.name}"
    if adapter is not None:
        config = json.loads((adapter / "adapter_config.json").read_text())
        if (config.get("base_model_name_or_path"), config.get("revision")) != (BASE, REVISION):
            raise ValueError("adapter was trained against a different base revision")
        adapter_digest = hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes())
        if args.adapter:
            source = "local"
    torch.manual_seed(args.seed)
    model, processor = load(512)
    if adapter is not None:
        model = PeftModel.from_pretrained(model, str(adapter))
    FastModel.for_inference(model)
    tok = getattr(processor, "tokenizer", processor)
    tok.padding_side = "left"
    eos_ids = model.generation_config.eos_token_id
    eos = set(eos_ids if isinstance(eos_ids, list) else [eos_ids])
    results = []
    with torch.inference_mode():
        for start in range(0, len(questions), args.batch_size):
            batch = questions[start : start + args.batch_size]
            prompts = [template(tok, row["question"]) for row in batch]
            inputs = tok(prompts, add_special_tokens=False, padding=True, return_tensors="pt").to(
                "cuda"
            )
            started = time.monotonic()
            output = model.generate(**inputs, max_new_tokens=args.tokens, do_sample=False)
            elapsed = round(time.monotonic() - started, 3)
            for question, row in zip(batch, output, strict=True):
                generated = row[inputs.input_ids.shape[-1] :].tolist()
                stop = next((i for i, token in enumerate(generated) if token in eos), None)
                completion = tok.decode(generated if stop is None else generated[:stop])
                answer = final_answer(completion)
                score = coverage(answer, question["keywords"])
                results.append(
                    {
                        **question,
                        "answer": answer,
                        "coverage": score,
                        "generated_tokens": len(generated) if stop is None else stop + 1,
                        "at_token_limit": stop is None and len(generated) == args.tokens,
                        "batch_seconds": elapsed,
                    }
                )
                print(f"{question['id']} {score:.2f} {answer[:90]}", flush=True)
    groups = {
        "overall": results,
        "in_corpus": [result for result in results if result["in_corpus"]],
        "general": [result for result in results if not result["in_corpus"]],
    }
    return {
        "base": BASE,
        "base_revision": REVISION,
        "adapter": source,
        "adapter_sha256": adapter_digest.hexdigest() if adapter is not None else None,
        "question_sha256": hashlib.sha256(raw).hexdigest(),
        "prompt": SYSTEM,
        "template_date": DATE,
        "reasoning_effort": "low",
        "decoding": {
            "do_sample": False,
            "seed": args.seed,
            "max_new_tokens": args.tokens,
            "batch_size": args.batch_size,
        },
        "runtime": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(),
        },
        "coverage": {
            name: statistics.mean(r["coverage"] for r in rows)
            for name, rows in groups.items()
            if rows
        },
        "results": results,
    }


def compare_reports(reports: list[dict]) -> str:
    first = reports[0]
    for report in reports[1:]:
        for field in (
            "base",
            "base_revision",
            "question_sha256",
            "prompt",
            "template_date",
            "reasoning_effort",
            "decoding",
        ):
            if first[field] != report[field]:
                raise ValueError(f"reports disagree on {field}")
        if [row["id"] for row in first["results"]] != [row["id"] for row in report["results"]]:
            raise ValueError("reports contain different question IDs")
    groups = list(first["coverage"])
    lines = [
        "| Adapter | " + " | ".join(groups) + " | No answer |",
        "|---|" + "---:|" * (len(groups) + 1),
    ]
    for report in reports:
        scores = " | ".join(f"{report['coverage'][group]:.3f}" for group in groups)
        missing = sum(not row["answer"] for row in report["results"])
        lines.append(f"| {report['adapter']} | {scores} | {missing} |")
    return "\n".join(lines)


def self_test() -> None:
    assert coverage("PÃO em água salgada", ["pao", "oxigênio|agua", "mar"]) == 2 / 3
    assert coverage("anything", []) == 0
    assert (
        final_answer(
            " to=self<|message|>parallel<|eom|><|start|>assistant to=user<|message|>Float.<|eot|>"
        )
        == "Float."
    )
    assert final_answer(" to=self<|message|>parallel<|eom|>") == ""
    q = {"id": "1", "question": "What?", "in_corpus": False, "keywords": ["x"]}
    try:
        questions_from(json.dumps([q, q]).encode())
    except ValueError as error:
        assert "duplicate" in str(error)
    else:
        raise AssertionError("duplicate questions were accepted")
    print("eval_ocean self-test: ok")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=QUESTION_FILE)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--version")
    parser.add_argument("--repo", default="h0ffmann/marola-gpt")
    parser.add_argument("--tokens", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--compare", nargs="+", type=Path, help="compare reports from the same run settings"
    )
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.compare:
        print(compare_reports([json.loads(path.read_text()) for path in args.compare]))
        return
    if args.out is None or min(args.tokens, args.batch_size) < 1:
        parser.error("--out is required and --tokens and --batch-size must be positive")
    with args.out.open("x", encoding="utf-8") as output:
        try:
            report = evaluate(args)
        except BaseException:
            args.out.unlink()
            raise
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
