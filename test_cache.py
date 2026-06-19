import tritonclient.http as httpclient
import numpy as np
import time

client = httpclient.InferenceServerClient("localhost:8000")

img = np.random.randn(1, 3, 224, 224).astype(np.float32)
inputs = [httpclient.InferInput("input", img.shape, "FP32")]
inputs[0].set_data_from_numpy(img)

# 첫 요청 (캐시 미스 — GPU 추론)
start = time.perf_counter()
result1 = client.infer("resnet50", inputs)
first_latency = (time.perf_counter() - start) * 1000

# 동일 입력 재요청 (캐시 히트 — 메모리 반환)
start = time.perf_counter()
result2 = client.infer("resnet50", inputs)
cache_latency = (time.perf_counter() - start) * 1000

print(f"첫 요청 (캐시 미스): {first_latency:.2f} ms")
print(f"재요청 (캐시 히트):  {cache_latency:.2f} ms")
print(f"속도 향상: {first_latency / cache_latency:.1f}x")

# 결과 일치 확인
np.testing.assert_array_equal(
    result1.as_numpy("output"),
    result2.as_numpy("output"),
)
print("결과 일치 확인 통과")
