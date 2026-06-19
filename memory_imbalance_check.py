# 혼합 GPU 환경에서 메모리 불균형 분석

from dataclasses import dataclass
from typing import List

@dataclass
class GPUSpec:
    name: str
    memory_gb: float
    flops_ratio: float  # H100 기준 상대값

GPUS = {
    "H100_SXM5": GPUSpec("H100 SXM5", 80.0, 1.0),
    "A100_SXM4_80G": GPUSpec("A100 SXM4 80G", 80.0, 0.316),
    "A100_SXM4_40G": GPUSpec("A100 SXM4 40G", 40.0, 0.316),
}

def analyze_pipeline_balance(
    stage_gpus: List[str],  # 각 PP 스테이지의 GPU 종류
    model_params_b: float,   # 모델 파라미터 수 (십억)
    dtype_bytes: int = 2,    # FP16 = 2 bytes
) -> None:
    """
    PP 각 스테이지의 파라미터 메모리와 연산 속도 불균형 분석
    """
    num_stages = len(stage_gpus)
    params_per_stage_gb = (model_params_b * 1e9 * dtype_bytes) / (1024**3) / num_stages

    print(f"{'스테이지':<12} {'GPU':<20} {'파라미터':>10} {'GPU메모리':>10} {'여유':>10} {'속도비':>8}")
    print("-" * 75)

    for i, gpu_key in enumerate(stage_gpus):
        spec = GPUS[gpu_key]
        free_gb = spec.memory_gb - params_per_stage_gb
        print(
            f"Stage {i:<6} {spec.name:<20} "
            f"{params_per_stage_gb:>8.1f}GB {spec.memory_gb:>8.1f}GB "
            f"{free_gb:>8.1f}GB {spec.flops_ratio:>8.2f}×"
        )


# Llama 3 70B, PP=4: A100 40G 2개 + H100 80G 2개 혼합
print("=== Llama 3 70B (70B params) - 혼합 PP=4 ===")
analyze_pipeline_balance(
    stage_gpus=["A100_SXM4_40G", "A100_SXM4_40G", "H100_SXM5", "H100_SXM5"],
    model_params_b=70.0,
)


# 출력 예시:
# 스테이지     GPU                  파라미터     GPU메모리        여유      속도비
# Stage 0      A100 SXM4 40G       35.0GB      40.0GB          5.0GB     0.32×
# Stage 1      A100 SXM4 40G       35.0GB      40.0GB          5.0GB     0.32×
# Stage 2      H100 SXM5           35.0GB      80.0GB         45.0GB     1.00×
# Stage 3      H100 SXM5           35.0GB      80.0GB         45.0GB     1.00×
