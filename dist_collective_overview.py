# TensorRT-LLM Functional API - Collective 연산 사용 예시
import tensorrt_llm
from tensorrt_llm import functional as F
from tensorrt_llm.network import net_guard
import tensorrt as trt

def build_tp_linear_layer(network, input_tensor, weight, tp_rank, tp_size):
    """
    텐서 병렬 Linear 레이어: 행렬 곱 후 AllReduce
    """
    # 1. 부분 행렬 곱 (각 GPU가 자신의 weight shard로 계산)
    partial_output = F.matmul(input_tensor, weight)

    
    # 2. AllReduce: 모든 GPU의 부분 결과를 합산
    #    NVLink 환경이면 커스텀 커널, PCIe면 NCCL 기본 커널 사용
    full_output = F.allreduce(
        tensor=partial_output,
        group=list(range(tp_size)),  # 같은 TP 그룹의 rank들
        strategy=tensorrt_llm.AllReduceStrategy.AUTO,  # 자동 선택
    )
    

    return full_output
