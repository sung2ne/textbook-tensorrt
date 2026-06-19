import tritonclient.http as httpclient
import numpy as np

client = httpclient.InferenceServerClient(url="localhost:8000")

# 입력 텐서
x = np.random.randn(1, 3, 224, 224).astype(np.float32)
inputs = [httpclient.InferInput("input", x.shape, "FP32")]
inputs[0].set_data_from_numpy(x)

# 출력 요청
outputs = [httpclient.InferRequestedOutput("output")]

# 추론
result = client.infer("resnet50", inputs, outputs=outputs)
print(result.as_numpy("output").shape)  # (1, 1000)
