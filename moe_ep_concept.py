# MoE 전문가 병렬의 AlltoAll 통신 개념
import torch
import torch.distributed as dist

def moe_expert_parallel_step(
    hidden_states: torch.Tensor,  # [batch*seq, d_model]
    router_weights: torch.Tensor, # [batch*seq, num_experts]
    expert_rank: int,
    world_size: int,
):
    """
    각 GPU(rank)가 자신의 전문가만 처리하는 EP 구조.
    실제로는 dist.all_to_all()로 토큰을 올바른 GPU로 보냄.
    """
    num_experts_per_gpu = router_weights.shape[1] // world_size
    my_expert_ids = list(range(
        expert_rank * num_experts_per_gpu,
        (expert_rank + 1) * num_experts_per_gpu,
    ))

    # 내 GPU 담당 전문가로 라우팅된 토큰만 처리
    top2_experts = router_weights.topk(2, dim=-1).indices
    my_tokens_mask = torch.isin(top2_experts, torch.tensor(my_expert_ids))
    print(f"Rank {expert_rank}: {my_tokens_mask.sum().item()}개 토큰 처리")
