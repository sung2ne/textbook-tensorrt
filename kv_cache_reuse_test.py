# KV Cache Reuse 효과 측정

import time
import requests

TRITON_URL = "http://localhost:8000/v2/models/llama3-70b/generate"
SYSTEM_PROMPT = """당신은 전문적인 AI 어시스턴트입니다. """ * 100  # 긴 시스템 프롬프트

def measure_ttft(prompt: str, use_cache: bool = True) -> float:
    """첫 번째 토큰 수신까지의 시간 측정"""
    payload = {
        "text_input": SYSTEM_PROMPT + prompt,
        "max_tokens": 100,
        "stream": True,
        "return_context_logits": False,
    }

    start = time.perf_counter()
    with requests.post(TRITON_URL, json=payload, stream=True) as resp:
        for chunk in resp.iter_lines():
            if chunk:
                ttft = time.perf_counter() - start
                return ttft * 1000  # ms


# 첫 번째 요청: 캐시 미스 (KV Cache 빌드)
ttft_cold = measure_ttft("오늘 날씨는 어때요?")
print(f"Cold TTFT: {ttft_cold:.0f} ms")

# 두 번째 요청: 캐시 히트 (프리픽스 재사용)
ttft_warm = measure_ttft("내일 날씨는 어때요?")
print(f"Warm TTFT: {ttft_warm:.0f} ms")
print(f"TTFT 절감: {(1 - ttft_warm/ttft_cold)*100:.1f}%")

# 출력 예시:
# Cold TTFT: 1,240 ms
# Warm TTFT: 310 ms  ← 긴 공통 프리픽스를 캐시에서 재사용
# TTFT 절감: 75.0%
