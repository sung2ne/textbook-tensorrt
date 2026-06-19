import tritonclient.http as httpclient
import numpy as np
import time
import concurrent.futures

client = httpclient.InferenceServerClient("localhost:8000")

def send_request():
    """단건 요청 전송 및 레이턴시 측정."""
    inp = httpclient.InferInput("input", [1, 3, 224, 224], "FP32")
    inp.set_data_from_numpy(np.random.rand(1, 3, 224, 224).astype(np.float32))
    t0 = time.perf_counter()
    client.infer("resnet50", [inp])
    return (time.perf_counter() - t0) * 1000  # ms

# 동시 요청 20개로 배치 효율 테스트
latencies = []
with concurrent.futures.ThreadPoolExecutor(max_workers=20) as executor:
    futures = [executor.submit(send_request) for _ in range(200)]
    latencies = [f.result() for f in futures]

latencies.sort()
print(f"P50: {latencies[len(latencies)//2]:.1f}ms")
print(f"P99: {latencies[int(len(latencies)*0.99)]:.1f}ms")
print(f"처리량: {200 / sum(latencies) * 1000:.0f} req/s")
