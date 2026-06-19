import time
import logging
from enum import Enum

logger = logging.getLogger(__name__)

class Backend(Enum):
    TENSORRT = "tensorrt"
    PYTORCH = "pytorch"

class InferenceRouter:
    """TensorRT 실패 시 PyTorch로 자동 폴백하는 라우터."""

    def __init__(self, trt_client, pt_client, trt_ratio: float = 0.1):
        self.trt_client = trt_client
        self.pt_client = pt_client
        self.trt_ratio = trt_ratio    # TensorRT 트래픽 비율
        self._failure_count = 0
        self._failure_threshold = 5   # 5회 실패 시 자동 폴백
        self._backend = Backend.TENSORRT

    
    def infer(self, inputs: dict) -> dict:
        # 트래픽 분할: request_id 해시 기반
        import hashlib, time
        request_id = str(time.time_ns())
        use_trt = (
            int(hashlib.md5(request_id.encode()).hexdigest(), 16) % 100
            < int(self.trt_ratio * 100)
        )

        if use_trt and self._backend == Backend.TENSORRT:
            try:
                result = self.trt_client.infer(inputs)
                self._failure_count = 0   # 성공 시 카운터 리셋
                return {"result": result, "backend": "tensorrt"}
            except Exception as e:
                self._failure_count += 1
                logger.warning(f"TensorRT 추론 실패 ({self._failure_count}회): {e}")
                if self._failure_count >= self._failure_threshold:
                    logger.error("TensorRT 연속 실패. PyTorch로 자동 폴백.")
                    self._backend = Backend.PYTORCH
                # 이번 요청은 PyTorch로 처리
                return self._pt_infer(inputs)
        else:
            return self._pt_infer(inputs)

    def _pt_infer(self, inputs: dict) -> dict:
        result = self.pt_client.infer(inputs)
        return {"result": result, "backend": "pytorch"}

    def restore_trt(self):
        """수동으로 TensorRT 재활성화."""
        self._failure_count = 0
        self._backend = Backend.TENSORRT
        logger.info("TensorRT 백엔드 재활성화.")
    
