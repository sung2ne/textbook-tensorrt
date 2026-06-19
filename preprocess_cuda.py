# CUDA 기반 전처리 (cv2.cuda 활용)

import cv2
import numpy as np
import pycuda.driver as cuda

def preprocess_cuda(frame_bgr: np.ndarray, input_size: int = 640) -> np.ndarray:
    """
    BGR 프레임을 CUDA에서 전처리:
    BGR → RGB → 리사이즈 → float32 → CHW → [0,1] 정규화
    반환: (1, 3, 640, 640) numpy array
    """
    # GPU 업로드
    gpu_frame = cv2.cuda_GpuMat()
    gpu_frame.upload(frame_bgr)

    # BGR → RGB
    gpu_rgb = cv2.cuda.cvtColor(gpu_frame, cv2.COLOR_BGR2RGB)

    # 리사이즈 (letterbox 없이 단순 리사이즈 — 정확도보다 속도 우선)
    gpu_resized = cv2.cuda.resize(gpu_rgb, (input_size, input_size))

    # CPU 다운로드 후 정규화 (전체를 CUDA에서 하려면 커스텀 커널 필요)
    frame_resized = gpu_resized.download()
    frame_f32 = frame_resized.astype(np.float32) / 255.0
    chw = frame_f32.transpose(2, 0, 1)[np.newaxis]  # (1, 3, H, W)
    return np.ascontiguousarray(chw)
