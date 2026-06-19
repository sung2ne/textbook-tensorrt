# 파이프라인 병렬에서 노드 간 전달되는 활성화 텐서 크기 계산

def calc_activation_transfer(
    batch_size: int,
    seq_len: int,
    d_model: int,
    dtype_bytes: int = 2,  # FP16
) -> dict:
    """
    PP 경계에서 전달되는 활성화 텐서 크기 계산
    """
    total_bytes = batch_size * seq_len * d_model * dtype_bytes
    total_mb = total_bytes / (1024 ** 2)

    # 각 네트워크에서의 전송 시간
    networks = {
        "IB NDR 400G": 50 * 1024,   # MB/s
        "IB HDR 200G": 25 * 1024,   # MB/s
        "RoCE 100G":   12.5 * 1024, # MB/s
        "이더넷 10G":  1.25 * 1024, # MB/s
    }

    results = {"텐서 크기": f"{total_mb:.1f} MB"}
    for net, bw_mbs in networks.items():
        latency_ms = total_mb / bw_mbs * 1000
        results[net] = f"{latency_ms:.2f} ms"

    return results

# Llama 3 70B 기준: batch=32, seq=2048, d_model=8192
result = calc_activation_transfer(32, 2048, 8192)
for k, v in result.items():
    print(f"{k}: {v}")

# 출력 예시:
# 텐서 크기: 1024.0 MB
# IB NDR 400G: 20.48 ms
# IB HDR 200G: 40.96 ms
# RoCE 100G: 81.92 ms
# 이더넷 10G: 819.20 ms  ← 사실상 불가
