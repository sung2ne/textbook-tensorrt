# CUDA-aware MPI를 이용한 노드 간 파이프라인 활성화 전달
from mpi4py import MPI
import cupy as cp  # GPU 배열 (CUDA-aware MPI 지원)

def send_activation_to_next_stage(
    activation: cp.ndarray,  # GPU 메모리의 활성화 텐서
    next_rank: int,
    comm: MPI.Comm,
):
    """
    CUDA-aware MPI: GPU 메모리 → 네트워크 직접 전송 (CPU 우회)
    MVAPICH2 또는 OpenMPI + UCX 설정 필요
    """
    
    # CUDA-aware MPI는 cupy 배열을 CPU 복사 없이 직접 전송
    # 환경변수: MV2_USE_CUDA=1 또는 OMPI_MCA_osc=ucx
    comm.Send(activation, dest=next_rank, tag=42)
    

def recv_activation_from_prev_stage(
    shape: tuple,
    dtype,
    prev_rank: int,
    comm: MPI.Comm,
) -> cp.ndarray:
    buffer = cp.empty(shape, dtype=dtype)
    comm.Recv(buffer, source=prev_rank, tag=42)
    return buffer
