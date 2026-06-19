# 파이프라인 버블 비율 계산
def bubble_ratio(pp_stages: int, num_microbatches: int) -> float:
    """
    버블 비율 = (pp_stages - 1) / num_microbatches
    마이크로배치가 많을수록 버블 비율이 줄어듦
    """
    return (pp_stages - 1) / num_microbatches

# PP=4, 마이크로배치 수에 따른 버블 비율
for m in [4, 8, 16, 32]:
    ratio = bubble_ratio(4, m)
    print(f"마이크로배치 {m:2d}개: 버블 비율 {ratio:.1%}")

# 출력:
# 마이크로배치  4개: 버블 비율 75.0%  ← 매우 비효율적
# 마이크로배치  8개: 버블 비율 37.5%
# 마이크로배치 16개: 버블 비율 18.8%
# 마이크로배치 32개: 버블 비율  9.4%  ← 마이크로배치를 늘려야 효율적
