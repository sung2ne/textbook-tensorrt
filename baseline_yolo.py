import time
import torch
import numpy as np
from ultralytics import YOLO

def benchmark_pytorch_yolo(weights: str = "yolov8n.pt",
                             img_size: int = 640,
                             n_runs: int = 200) -> dict:
    model = YOLO(weights)
    model.to("cuda").half()

    dummy = torch.zeros(1, 3, img_size, img_size).cuda().half()

    # 워밍업
    with torch.no_grad():
        for _ in range(50):
            model.model(dummy)
    torch.cuda.synchronize()

    # 측정
    times = []
    with torch.no_grad():
        for _ in range(n_runs):
            t0 = time.perf_counter()
            model.model(dummy)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)

    mean_ms = np.mean(times)
    return {
        "mean_ms": mean_ms,
        "fps": 1000.0 / mean_ms,
        "p95_ms": np.percentile(times, 95),
    }
