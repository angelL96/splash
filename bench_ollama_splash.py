"""Mide la velocidad de un servidor compatible con OpenAI (Ollama o Splash)
con los mismos prompts y la misma forma de medir.

Uso:
    python3 bench_ollama_splash.py ollama
    python3 bench_ollama_splash.py splash
    python3 bench_ollama_splash.py ollama-26b
    python3 bench_ollama_splash.py splash-26b

Mide desde fuera, igual para los dos:
  - primer token: segundos hasta que llega el primer trozo de texto
    (sobre todo, leer el prompt);
  - generación: tokens por segundo desde el primer token hasta el último.
Respuestas sin pensar (reasoning_effort none), temperatura 0 y como mucho
MAX_TOKENS tokens cada una. Cada prompt se repite REPEATS veces y se queda
la mediana.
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
    "código": "Write a Python function that parses an ISO 8601 date string without using "
    "datetime, with a docstring and three tests.",
    "prosa": "Explica en unos cinco párrafos cómo funciona la fotosíntesis.",
    "lista": "List the 30 largest countries by area, one per line, with their capitals.",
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
        raise SystemExit("el servidor no devolvió texto o no dio el número de tokens")
    return first - start, (tokens - 1) / (last - first) if last > first else 0.0, tokens


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in SERVERS:
        raise SystemExit("uso: python3 bench_ollama_splash.py ollama|splash")
    base, model = SERVERS[sys.argv[1]]
    run(base, model, "Di hola.")  # calienta: carga el modelo si hace falta
    print(f"{sys.argv[1]} · {model}")
    for name, prompt in PROMPTS.items():
        results = [run(base, model, prompt) for _ in range(REPEATS)]
        ttft = statistics.median(r[0] for r in results)
        speed = statistics.median(r[1] for r in results)
        print(f"  {name:7} primer token {ttft:5.2f} s · generación {speed:5.1f} tok/s · {results[0][2]} tokens")


main()
