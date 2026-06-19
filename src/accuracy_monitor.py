import numpy as np
from scipy import stats
from prometheus_client import Histogram, Counter

OUTPUT_DIFF_HIST = Histogram(
    "model_output_max_abs_diff",
    "TensorRT vs PyTorch 출력 최대 절대 차이",
    buckets=[1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0]
)

ACCURACY_VIOLATION = Counter(
    "model_accuracy_violation_total",
    "정확도 회귀 위반 횟수"
)

def compare_outputs(
    trt_output: np.ndarray,
    pt_output: np.ndarray,
    threshold: float = 0.01
) -> bool:
    """두 모델 출력의 차이가 허용 범위 내인지 확인."""
    max_diff = np.abs(trt_output - pt_output).max()
    OUTPUT_DIFF_HIST.observe(float(max_diff))

    if max_diff > threshold:
        ACCURACY_VIOLATION.inc()
        return False

    # 소프트맥스 출력이면 상위 클래스 일치 확인
    if trt_output.ndim >= 1:
        trt_top1 = np.argmax(trt_output)
        pt_top1 = np.argmax(pt_output)
        if trt_top1 != pt_top1:
            ACCURACY_VIOLATION.inc()
            return False

    return True
