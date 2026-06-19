"""각 batch size에서 처리량 측정"""
import time
import tritonclient.http as httpclient
import numpy as np

client = httpclient.InferenceServerClient("localhost:8000")

for batch in [1, 2, 4, 8, 16, 32]:
    x = np.random.randn(batch, 3, 224, 224).astype(np.float32)
    inputs = [httpclient.InferInput("input", x.shape, "FP32")]
    inputs[0].set_data_from_numpy(x)
    
    start = time.time()
    for _ in range(100):
        client.infer("resnet50", inputs)
    elapsed = (time.time() - start) / 100
    print(f"batch={batch:3d}: {elapsed*1000:.2f}ms/req, "
          f"{batch/elapsed:.0f} img/s")

# 결과 예 (A100):
# batch=  1: 1.8ms/req,   556 img/s
# batch=  4: 2.5ms/req,  1600 img/s
# batch=  8: 3.2ms/req,  2500 img/s ← 처리량 효율 좋음
# batch= 16: 4.5ms/req,  3556 img/s
# batch= 32: 8.5ms/req,  3765 img/s ← marginal gain
