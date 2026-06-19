# 추론 지연의 분산을 측정해 실시간성 평가

import time
import numpy as np

def measure_latency(context, bindings, n_iter=500):
    """지연 측정 및 통계"""
    latencies = []
    for _ in range(n_iter):
        start = time.perf_counter()
        context.execute_v2(bindings=bindings)
        end = time.perf_counter()
        latencies.append((end - start) * 1000)

    arr = np.array(latencies[10:])  # 워밍업 제외
    return {
        "mean_ms": arr.mean(),
        "std_ms": arr.std(),
        "p99_ms": np.percentile(arr, 99),
        "p999_ms": np.percentile(arr, 99.9),
        "max_ms": arr.max(),
    }

# jetson_clocks 없이 실행 시 std_ms가 크게 증가함
# 실시간 시스템에서는 p99 지연을 기준으로 설계해야 함
