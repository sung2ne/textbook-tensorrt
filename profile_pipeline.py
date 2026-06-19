import time
import cv2
import numpy as np

def profile_stages(cap: cv2.VideoCapture, n_frames: int = 100) -> dict:
    times = {"capture": [], "preprocess": [], "inference": [], "postprocess": []}

    for _ in range(n_frames):
        t0 = time.perf_counter()
        ret, frame = cap.read()
        times["capture"].append((time.perf_counter() - t0) * 1000)

        t1 = time.perf_counter()
        # CPU 전처리: resize → BGR→RGB → normalize → CHW
        resized = cv2.resize(frame, (640, 640))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        chw = rgb.transpose(2, 0, 1)[np.newaxis]
        times["preprocess"].append((time.perf_counter() - t1) * 1000)

        # ... 추론 생략 ...

    return {k: np.mean(v) for k, v in times.items()}
