# Medusa Head 다중 GPU 배치 개념
import torch
import torch.nn as nn

class MedusaHead(nn.Module):
    """각 Head는 메인 모델 hidden state에서 독립적으로 토큰 예측"""
    def __init__(self, d_model: int, vocab_size: int, num_layers: int = 1):
        super().__init__()
        layers = []
        for _ in range(num_layers):
            layers.extend([nn.Linear(d_model, d_model), nn.SiLU()])
        layers.append(nn.Linear(d_model, vocab_size))
        self.net = nn.Sequential(*layers)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.net(hidden)


# Medusa Head들을 별도 GPU에 배치
num_medusa_heads = 4
hidden_size = 8192
vocab_size = 128256

# 메인 모델: GPU 0-3 (TP=4)
# Medusa Head: GPU 4 (별도)
medusa_device = torch.device("cuda:4")

medusa_heads = nn.ModuleList([
    MedusaHead(hidden_size, vocab_size).to(medusa_device)
    for _ in range(num_medusa_heads)
])

def medusa_decode_step(hidden_states: torch.Tensor) -> list:
    """
    hidden_states: 메인 모델의 마지막 hidden state [batch, d_model]
    각 Head가 병렬로 다음 K번째 토큰 예측
    """
    # hidden을 Medusa GPU로 이동
    h = hidden_states.to(medusa_device)

    # 모든 Head 병렬 실행
    predictions = [head(h) for head in medusa_heads]  # 각 [batch, vocab]
    tokens = [p.argmax(dim=-1) for p in predictions]
    return tokens
