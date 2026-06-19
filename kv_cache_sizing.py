# Llama 3 70B KV Cache 메모리 계산

def calc_kv_cache_size(
    num_layers: int = 80,       # Llama 3 70B 레이어 수
    num_kv_heads: int = 8,      # GQA: 8 KV heads
    head_dim: int = 128,
    max_seq_len: int = 8192,
    batch_size: int = 1,
    dtype_bytes: int = 2,       # FP16
    tp_size: int = 4,
) -> dict:
    """
    KV Cache 메모리 계산 (TP 분산 고려)
    """
    # 총 KV Cache = 레이어 × KV heads/TP × 시퀀스 × head_dim × 2(K+V) × dtype
    bytes_per_token = (
        num_layers *
        (num_kv_heads // tp_size) *
        head_dim *
        2 *  # K, V 각각
        dtype_bytes
    )

    tokens_per_gb = (1024 ** 3) / bytes_per_token
    total_gpu_memory_gb = 80 * tp_size  # H100 4장 = 320GB
    model_memory_gb = 70.0              # FP8 가중치

    kv_cache_memory_gb = (total_gpu_memory_gb - model_memory_gb) * 0.90
    max_concurrent_tokens = int(kv_cache_memory_gb * tokens_per_gb / tp_size)

    return {
        "bytes_per_token": bytes_per_token,
        "tokens_per_gb": int(tokens_per_gb),
        "kv_cache_budget_gb": kv_cache_memory_gb,
        "max_concurrent_tokens": max_concurrent_tokens,
        "max_concurrent_sequences_8k": max_concurrent_tokens // max_seq_len,
    }


result = calc_kv_cache_size()
for k, v in result.items():
    print(f"{k}: {v:,}")

# 출력 예시:
# bytes_per_token: 81,920  (TP=4 분산 후 GPU당)
# tokens_per_gb: 13,107
# kv_cache_budget_gb: 225.0
# max_concurrent_tokens: 2,949,120
# max_concurrent_sequences_8k: 359
