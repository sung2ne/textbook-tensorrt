import tritonclient.http as httpclient
import numpy as np

client = httpclient.InferenceServerClient(url="localhost:8000")

# 서버 상태 확인
assert client.is_server_live(), "서버가 응답하지 않습니다."
assert client.is_model_ready("resnet50"), "모델이 준비되지 않았습니다."

# 입력 준비
img = np.random.randn(1, 3, 224, 224).astype(np.float32)
inputs = [httpclient.InferInput("input", img.shape, "FP32")]
inputs[0].set_data_from_numpy(img)

outputs = [httpclient.InferRequestedOutput("output")]

# 동기 추론
result = client.infer("resnet50", inputs, outputs=outputs)
logits = result.as_numpy("output")
print(f"top-1: {logits.argmax()}, score: {logits.max():.4f}")
