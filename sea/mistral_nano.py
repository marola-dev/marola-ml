"""Local text inference for Mistral 5 Nano through llama-server."""

import json
import urllib.error
import urllib.request

MODEL = "marola-mistral-nano"
URL = "http://127.0.0.1:8095"


def generate(
    prompt: str, tokens: int, temperature: float, top_k: int, seed: int, url: str = URL
) -> str:
    if not prompt.strip():
        raise SystemExit("ask: give a question to answer")
    if tokens < 1:
        raise SystemExit("ask: --tokens must be positive")
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": tokens,
        "temperature": temperature,
        "top_k": top_k,
        "seed": seed,
    }
    request = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            result = json.load(response)
    except (urllib.error.URLError, TimeoutError, ValueError) as error:
        raise SystemExit(f"ask: Mistral 5 Nano at {url} failed: {error}") from error
    if not isinstance(result, dict) or result.get("model") != MODEL:
        raise SystemExit(f"ask: expected the {MODEL!r} model alias at {url}")
    try:
        answer = result["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise SystemExit("ask: Mistral 5 Nano returned an invalid reply") from error
    if not isinstance(answer, str) or not answer.strip():
        raise SystemExit("ask: Mistral 5 Nano returned no final answer")
    return answer.strip()
