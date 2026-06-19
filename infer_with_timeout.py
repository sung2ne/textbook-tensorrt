import tritonclient.grpc as grpcclient
import numpy as np

client = grpcclient.InferenceServerClient(url="localhost:8001")

img = np.random.randn(1, 3, 224, 224).astype(np.float32)
inputs = [grpcclient.InferInput("input", img.shape, "FP32")]
inputs[0].set_data_from_numpy(img)

try:
    result = client.infer(
        "resnet50",
        inputs,
        client_timeout=5.0,   # 5초 타임아웃
    )
    print(result.as_numpy("output").argmax())
except grpcclient.InferenceServerException as e:
    print(f"추론 실패: {e}")
