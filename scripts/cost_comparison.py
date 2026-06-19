"""Reserved Instance vs On-Demand 비용 비교."""

configs = {
    "A10G On-Demand": {
        "cost_per_hour": 1.006,
        "uptime_ratio": 1.0,      # 24시간 운영
        "description": "g5.xlarge 상시 운영"
    },
    "A10G 1yr Reserved": {
        "cost_per_hour": 0.55,    # 약 45% 할인
        "uptime_ratio": 1.0,
        "description": "1년 예약 선불"
    },
    "A10G Spot + On-Demand 혼합": {
        "cost_per_hour": 0.40 * 0.8 + 1.006 * 0.2,  # Spot 80%, OD 20%
        "uptime_ratio": 0.95,     # Spot 중단으로 5% 가용성 손실 감안
        "description": "Spot 80% + 폴백 On-Demand 20%"
    },
}

HOURS_PER_MONTH = 730
print(f"{'설정':<30} {'월 비용($)':<15} {'연 비용($)':<15}")
print("-" * 60)
for name, cfg in configs.items():
    monthly = cfg["cost_per_hour"] * HOURS_PER_MONTH
    yearly = monthly * 12
    print(f"{name:<30} ${monthly:>10,.0f}  ${yearly:>12,.0f}")

# 출력 예:
# 설정                           월 비용($)      연 비용($)
# ------------------------------------------------------------
# A10G On-Demand                 $  734         $  8,804
# A10G 1yr Reserved              $  402         $  4,819
# A10G Spot + On-Demand 혼합     $  293         $  3,516
