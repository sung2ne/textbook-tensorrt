import tensorrt as trt
import numpy as np
import time

logger = trt.Logger(trt.Logger.WARNING)
with open("engines/resnet50_dynamic.trt", "rb") as f:
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(f.read())

context = engine.create_execution_context()

results = {}
for batch_size in [1, 2, 4, 8, 16, 32]:
    context.set_input_shape("input", (batch_size, 3, 224, 224))

    dummy = np.random.rand(batch_size, 3, 224, 224).astype(np.float32)

    # 워밍업 10회
    for _ in range(10):
        context.execute_v2([dummy.ctypes.data])

    # 측정 100회
    t0 = time.perf_counter()
    for _ in range(100):
        context.execute_v2([dummy.ctypes.data])
    elapsed = (time.perf_counter() - t0) / 100 * 1000

    results[batch_size] = elapsed
    print(f"batch={batch_size:2d}: {elapsed:.2f}ms  "
          f"({batch_size / elapsed * 1000:.0f} samples/s)")

# 예상 출력:
# batch= 1: 1.82ms  (  549 samples/s)
# batch= 4: 3.11ms  ( 1286 samples/s)
# batch= 8: 5.24ms  ( 1527 samples/s)
# batch=16: 9.87ms  ( 1621 samples/s)
# batch=32: 18.9ms  ( 1693 samples/s)
