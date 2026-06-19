# KV Cache 메모리와 처리량 간의 트레이드오프 분석

def analyze_kv_throughput_tradeoff(
    kv_cache_fraction: float,  # KV Cache에 할당하는 GPU 메모리 비율
) -> dict:
    """
    kv_cache_fraction이 높을수록 동시 사용자는 증가하지만
    작은 배치가 더 많이 생성되어 GPU 활용률이 달라짐
    """
    # 가정: H100 4장, FP8 가중치 70GB
    total_gpu_memory_per_gpu_gb = 80.0
    model_memory_per_gpu_gb = 70.0 / 4  # TP=4로 분산
    available_gb = total_gpu_memory_per_gpu_gb - model_memory_per_gpu_gb

    kv_gb = available_gb * kv_cache_fraction
    other_gb = available_gb * (1 - kv_cache_fraction)  # 활성화, 임시 버퍼

    # KV Cache 토큰 수 (근사)
    bytes_per_token = 81920  # Llama 3 70B, TP=4 기준
    max_tokens = int(kv_gb * 1024**3 / bytes_per_token)
    max_concurrent_seq_8k = max_tokens // 8192

    # 너무 높은 kv_fraction은 활성화 버퍼 부족으로 배치 크기 제한
    max_batch = min(128, int(other_gb * 1024**3 / (8192 * 2 * 4)))  # 근사

    return {
        "kv_fraction": f"{kv_cache_fraction:.0%}",
        "kv_budget_gb": round(kv_gb, 1),
        "max_concurrent_seq": max_concurrent_seq_8k,
        "max_batch_size": max_batch,
    }


print(f"{'KV%':<8} {'KV예산':>8} {'동시시퀀스':>12} {'최대배치':>10}")
for frac in [0.70, 0.80, 0.85, 0.90, 0.95]:
    r = analyze_kv_throughput_tradeoff(frac)
    print(f"{r['kv_fraction']:<8} {r['kv_budget_gb']:>6.1f}GB "
          f"{r['max_concurrent_seq']:>12} {r['max_batch_size']:>10}")
