"""Measure the speed of an OpenAI-compatible server (Ollama or Splash)
with the same prompts and the same method.

Usage:
    python3 bench_ollama_splash.py ollama
    python3 bench_ollama_splash.py splash
    python3 bench_ollama_splash.py ollama-26b
    python3 bench_ollama_splash.py splash-26b

Both are measured from the outside, in the same way:
  - first token: seconds until the first piece of text arrives
    (mostly, reading the prompt);
  - generation: tokens per second from the first token to the last.
Answers without thinking (reasoning_effort none), temperature 0 and at most
MAX_TOKENS tokens each. Each prompt runs REPEATS times and the median is
kept.
"""

import json
import statistics
import sys
import time
import urllib.request

SERVERS = {
    "ollama": ("http://localhost:11434/v1", "hf.co/unsloth/gemma-4-12b-it-GGUF:UD-Q4_K_XL"),
    "splash": ("http://127.0.0.1:8011/v1", "unsloth/gemma-4-12b-it-GGUF"),
    "ollama-26b": ("http://localhost:11434/v1", "hf.co/unsloth/gemma-4-26B-A4B-it-GGUF:UD-Q4_K_XL"),
    "splash-26b": ("http://127.0.0.1:8011/v1", "unsloth/gemma-4-26B-A4B-it-GGUF"),
}
PROMPTS = {
    "code": "Write a Python function that parses an ISO 8601 date string without using "
    "datetime, with a docstring and three tests.",
    "prose": "Explain in about five paragraphs how photosynthesis works.",
    "list": "List the 30 largest countries by area, one per line, with their capitals.",
}
MAX_TOKENS = 400
REPEATS = 3


def run(base, model, prompt):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "reasoning_effort": "none",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    request = urllib.request.Request(
        base + "/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    first = last = None
    tokens = None
    with urllib.request.urlopen(request) as response:
        for line in response:
            line = line.strip()
            if not line.startswith(b"data:") or line == b"data: [DONE]":
                continue
            chunk = json.loads(line[5:])
            if chunk.get("usage"):
                tokens = chunk["usage"]["completion_tokens"]
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                    now = time.perf_counter()
                    first = first or now
                    last = now
    if tokens is None or first is None:
        raise SystemExit("the server returned no text or did not report the number of tokens")
    return first - start, (tokens - 1) / (last - first) if last > first else 0.0, tokens


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in SERVERS:
        raise SystemExit("usage: python3 bench_ollama_splash.py " + "|".join(SERVERS))
    base, model = SERVERS[sys.argv[1]]
    run(base, model, "Say hello.")  # warm up: loads the model if needed
    print(f"{sys.argv[1]} · {model}")
    for name, prompt in PROMPTS.items():
        results = [run(base, model, prompt) for _ in range(REPEATS)]
        ttft = statistics.median(r[0] for r in results)
        speed = statistics.median(r[1] for r in results)
        print(f"  {name:7} first token {ttft:5.2f} s · generation {speed:5.1f} tok/s · {results[0][2]} tokens")


main()
