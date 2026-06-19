import tritonclient.grpc as grpcclient
import numpy as np

client = grpcclient.InferenceServerClient(url="localhost:8001")

img = np.random.randn(1, 3, 224, 224).astype(np.float32)
inputs = [grpcclient.InferInput("input", img.shape, "FP32")]
inputs[0].set_data_from_numpy(img)

outputs = [grpcclient.InferRequestedOutput("output")]

result = client.infer("resnet50", inputs, outputs=outputs)
logits = result.as_numpy("output")
print(f"top-1: {logits.argmax()}, score: {logits.max():.4f}")
