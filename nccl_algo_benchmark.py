# NCCL 알고리즘별 성능 측정
import torch
import torch.distributed as dist
import time
import os

def benchmark_allreduce_with_algo(
    tensor_mb: float,
    algo: str,
    proto: str,
    warmup: int = 20,
    iters: int = 100,
):
    os.environ["NCCL_ALGO"] = algo
    os.environ["NCCL_PROTO"] = proto

    num_elements = int(tensor_mb * 1024 * 1024 / 4)
    tensor = torch.randn(num_elements, device="cuda")

    # 워밍업
    for _ in range(warmup):
        dist.all_reduce(tensor)
    torch.cuda.synchronize()

    # 측정
    start = time.perf_counter()
    for _ in range(iters):
        dist.all_reduce(tensor)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    avg_ms = elapsed / iters * 1000
    world_size = dist.get_world_size()
    bw_gbps = (tensor_mb / 1024) * (2 * (world_size - 1) / world_size) / (elapsed / iters)

    print(f"{algo}/{proto}: {avg_ms:.2f} ms, {bw_gbps:.1f} GB/s")
