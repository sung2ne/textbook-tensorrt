# 비대칭 GPU 클러스터에서 레이어 수 균형 배분
# H100이 A100보다 3.17배 빠르므로 레이어를 더 많이 할당

def balanced_layer_assignment(
    total_layers: int,
    h100_stages: int,
    a100_stages: int,
    h100_speed: float = 3.17,  # A100 대비 상대 속도
    a100_speed: float = 1.0,
) -> dict:
    """
    각 스테이지가 비슷한 시간에 처리를 완료하도록 레이어 배분
    """
    total_weight = h100_stages * h100_speed + a100_stages * a100_speed
    h100_layers_total = int(total_layers * (h100_stages * h100_speed / total_weight))
    a100_layers_total = total_layers - h100_layers_total

    return {
        "h100_layers_per_stage": h100_layers_total // h100_stages,
        "a100_layers_per_stage": a100_layers_total // a100_stages,
        "h100_total": h100_layers_total,
        "a100_total": a100_layers_total,
        "balance_ratio": h100_layers_total / h100_stages / (a100_layers_total / a100_stages),
    }


result = balanced_layer_assignment(
    total_layers=80,
    h100_stages=2,
    a100_stages=2,
)
print(result)
# {'h100_layers_per_stage': 30, 'a100_layers_per_stage': 10,
#  'h100_total': 60, 'a100_total': 20, 'balance_ratio': 3.0}
# → H100 스테이지당 30레이어, A100 스테이지당 10레이어로 균형
