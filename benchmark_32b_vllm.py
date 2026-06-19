import time
import requests
import numpy as np

def benchmark_single_user(url: str, n_requests: int = 50) -> dict:
    """단일 사용자 TTFT/TPOT 측정."""
    payload = {
        "model": "Qwen/Qwen2.5-32B-Instruct-AWQ",
        "messages": [{"role": "user",
                      "content": "파이썬으로 퀵소트를 구현해줘."}],
        "max_tokens": 256,
        "stream": False,
    }
    latencies = []
    for _ in range(n_requests):
        t0 = time.perf_counter()
        r = requests.post(f"{url}/chat/completions", json=payload, timeout=120)
        latencies.append((time.perf_counter() - t0) * 1000)
        resp = r.json()

    tokens = resp["usage"]["completion_tokens"]
    mean_ms = float(np.mean(latencies))
    return {
        "mean_e2e_ms": mean_ms,
        "tpot_ms": mean_ms / tokens,
        "tokens_per_sec": tokens / (mean_ms / 1000),
    }
