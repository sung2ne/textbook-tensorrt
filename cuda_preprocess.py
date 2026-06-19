import cupy as cp
import numpy as np
import pycuda.driver as cuda

# CuPy를 활용한 GPU 전처리
# cv2.cuda (OpenCV CUDA 모듈)도 사용 가능하지만 CuPy가 더 유연합니다.


def preprocess_cuda(frame_bgr_cpu: np.ndarray,
                    target_size: int = 640) -> cp.ndarray:
    """
    CPU BGR 프레임을 GPU에서 전처리.
    반환: (1, 3, target_size, target_size) float32 CuPy 배열.
    """
    # CPU → GPU 전송
    frame_gpu = cp.asarray(frame_bgr_cpu)

    # BGR → RGB (채널 순서 변경)
    frame_rgb = frame_gpu[:, :, ::-1]

    # Resize (bilinear)
    h, w = frame_rgb.shape[:2]
    if (h, w) != (target_size, target_size):
        # cupy 자체 resize 없음 → cv2.cuda 사용
        import cv2
        frame_cpu = cp.asnumpy(frame_rgb)
        resized = cv2.resize(frame_cpu, (target_size, target_size),
                             interpolation=cv2.INTER_LINEAR)
        frame_gpu = cp.asarray(resized)
    else:
        frame_gpu = frame_rgb

    # HWC → CHW, 정규화 [0, 1]
    chw = frame_gpu.transpose(2, 0, 1).astype(cp.float32) / 255.0
    return chw[cp.newaxis]  # (1, 3, H, W)
