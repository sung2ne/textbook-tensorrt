# 다중 GPU에서 Draft/Target 분리 배치
import torch
import torch.distributed as dist
from tensorrt_llm import LLM
from tensorrt_llm.llmapi import KvCacheConfig, BuildConfig


# Draft 모델: GPU 0에 단독 배치 (Llama-3 8B)
draft_llm = LLM(
    model="./llama3-8b-fp8-ckpt",
    tensor_parallel_size=1,
    device_ids=[0],  # GPU 0만 사용
    build_config=BuildConfig(max_batch_size=64, max_seq_len=8192),
)

# Target 모델: GPU 1-3에 TP=3으로 배치 (Llama-3 70B)
target_llm = LLM(
    model="./llama3-70b-fp8-ckpt",
    tensor_parallel_size=3,
    device_ids=[1, 2, 3],  # GPU 1, 2, 3 사용
    build_config=BuildConfig(max_batch_size=64, max_seq_len=8192),
)
