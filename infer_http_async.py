import tritonclient.http as httpclient
import numpy as np
from concurrent.futures import ThreadPoolExecutor

client = httpclient.InferenceServerClient(url="localhost:8000", concurrency=8)

completed = []

def callback(result, error):
    if error:
        print(f"오류: {error}")
    else:
        logits = result.as_numpy("output")
        completed.append(logits.argmax())

# 비동기 추론 발송
futures = []
for i in range(32):
    img = np.random.randn(1, 3, 224, 224).astype(np.float32)
    inputs = [httpclient.InferInput("input", img.shape, "FP32")]
    inputs[0].set_data_from_numpy(img)

    future = client.async_infer(
        "resnet50",
        inputs,
        callback=callback,
        outputs=[httpclient.InferRequestedOutput("output")],
    )
    futures.append(future)

# 모든 결과 대기
for f in futures:
    f.get()

print(f"완료된 요청 수: {len(completed)}")
