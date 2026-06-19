# 전체 파이프라인 지연 측정

python3 -c "
import time, cv2, numpy as np
from preprocess_cuda import preprocess_cuda
from trt_infer import TRTInference

model = TRTInference('yolov8n_int8.engine')
frame = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)

latencies = []
for _ in range(300):
    t0 = time.perf_counter()
    inp = preprocess_cuda(frame, 640)
    out = model.infer(inp)
    latencies.append((time.perf_counter() - t0) * 1000)

import numpy as np
arr = np.array(latencies[30:])
print(f'평균 지연: {arr.mean():.1f} ms')
print(f'p99 지연: {np.percentile(arr, 99):.1f} ms')
print(f'최대 지연: {arr.max():.1f} ms')
print(f'FPS: {1000/arr.mean():.1f}')
"
