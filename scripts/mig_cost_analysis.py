"""H100 MIG 분할 비용 효율 분석."""

H100_COST_PER_HOUR = 98.32 / 8   # p5.48xlarge 1 GPU 기준 (8GPU 인스턴스)
MIG_1G_RATIO = 1 / 7              # 1g 슬라이스 = GPU의 1/7

print("=== MIG 분할 비용 분석 ===")
print(f"H100 전체 GPU 비용: ${H100_COST_PER_HOUR:.3f}/h")
print(f"MIG 1g.10gb 비용:   ${H100_COST_PER_HOUR * MIG_1G_RATIO:.3f}/h")
print()

# 서비스 성격별 권장 분할
configs = [
    ("이미지 분류 (7B 미만 모델)", 7, "1g.10gb"),
    ("중형 NLP (배치 처리)", 3, "2g.20gb"),
    ("대형 LLM (단일 추론)", 1, "7g.80gb (분할 없음)"),
]

for name, count, profile in configs:
    cost = H100_COST_PER_HOUR / count if count <= 7 else H100_COST_PER_HOUR
    print(f"{name}: {count}x {profile} = ${cost:.3f}/h per slice")
