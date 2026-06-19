# AllReduce 대역폭 측정 스크립트
import torch
import torch.distributed as dist
import time

def benchmark_allreduce(tensor_size_mb: float, backend: str = "nccl"):
    """
    AllReduce 대역폭 측정
    NVLink 환경: ~600 GB/s (양방향 기준)
    PCIe 환경: ~32-64 GB/s
    """
    if not dist.is_initialized():
        dist.init_process_group(backend=backend)

    num_elements = int(tensor_size_mb * 1024 * 1024 / 4)  # float32
    tensor = torch.randn(num_elements, device="cuda")

    # 워밍업
    for _ in range(10):
        dist.all_reduce(tensor)
    torch.cuda.synchronize()

    # 측정
    start = time.perf_counter()
    iterations = 100
    for _ in range(iterations):
        dist.all_reduce(tensor)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    world_size = dist.get_world_size()
    # AllReduce 알고리즘 효율: 2*(N-1)/N
    algo_efficiency = 2 * (world_size - 1) / world_size
    data_gb = tensor_size_mb / 1024 * algo_efficiency
    bandwidth_gbps = data_gb / (elapsed / iterations)

    print(f"텐서 크기: {tensor_size_mb:.0f} MB")
    print(f"대역폭: {bandwidth_gbps:.1f} GB/s")
    print(f"평균 레이턴시: {elapsed/iterations*1000:.2f} ms")
