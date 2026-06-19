# 텐서 병렬에서 Linear 레이어가 분할되는 방식 개념 설명
import torch

# 원래 가중치: [4096, 4096]
W_full = torch.randn(4096, 4096)

# TP=4: 각 GPU가 [4096, 1024]만 보유
W_shards = W_full.chunk(4, dim=1)

# 각 GPU에서 부분 행렬 곱 수행
x = torch.randn(1, 4096)
partial_results = [x @ W_shards[i] for i in range(4)]

# 전체 결과를 합치려면 AllReduce(또는 AllGather)가 필요
result = torch.cat(partial_results, dim=1)  # [1, 4096]
print(f"부분 결과 크기: {[r.shape for r in partial_results]}")
print(f"합친 결과 크기: {result.shape}")
