import tritonclient.grpc as grpcclient
import numpy as np
import threading

client = grpcclient.InferenceServerClient(url="localhost:8001")
results = []
lock = threading.Lock()

def callback(result, error):
    if error:
        print(f"오류: {error}")
        return
    with lock:
        results.append(result.as_numpy("output"))

futures = []
for i in range(64):
    img = np.random.randn(1, 3, 224, 224).astype(np.float32)
    inputs = [grpcclient.InferInput("input", img.shape, "FP32")]
    inputs[0].set_data_from_numpy(img)

    future = client.async_infer(
        "resnet50",
        inputs,
        callback=callback,
        outputs=[grpcclient.InferRequestedOutput("output")],
    )
    futures.append(future)

for f in futures:
    f.get()

print(f"완료: {len(results)}개 결과 수신")
