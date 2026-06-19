# 비대칭 GPU 클러스터에서 최적 배치 계산

def find_optimal_placement(
    h100_count: int,
    a100_count: int,
    model_layers: int,
) -> dict:
    """
    H100과 A100이 혼합된 환경에서 동종 TP 그룹을 유지하는 배치 찾기
    """
    total_gpus = h100_count + a100_count

    # H100과 A100을 별도 PP 스테이지로 분리
    if h100_count % 2 == 0 and a100_count % 2 == 0:
        # H100 노드와 A100 노드가 각각 짝수인 경우
        h100_tp = min(h100_count, 8)
        a100_tp = min(a100_count, 8)
        h100_layers = int(model_layers * (h100_count / total_gpus))
        a100_layers = model_layers - h100_layers

        return {
            "h100_stage": {"tp": h100_tp, "layers": f"0-{h100_layers-1}"},
            "a100_stage": {"tp": a100_tp, "layers": f"{h100_layers}-{model_layers-1}"},
            "note": "H100 스테이지를 앞에 배치 (임베딩 처리 속도 중요)",
        }


result = find_optimal_placement(h100_count=4, a100_count=4, model_layers=80)
print(result)
# {'h100_stage': {'tp': 4, 'layers': '0-39'},
#  'a100_stage': {'tp': 4, 'layers': '40-79'},
#  'note': 'H100 스테이지를 앞에 배치 (임베딩 처리 속도 중요)'}
