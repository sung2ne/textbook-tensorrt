import numpy as np
import json

# 운영 로그에서 배치 크기 분포 수집 (예시)
with open("logs/batch_sizes.json") as f:
    batch_sizes = json.load(f)

arr = np.array(batch_sizes)
print(f"P50 (opt 권장): {np.percentile(arr, 50):.0f}")
print(f"P90 (max 기준): {np.percentile(arr, 90):.0f}")
print(f"P99 (max 상한): {np.percentile(arr, 99):.0f}")
print(f"최댓값:         {arr.max()}")

# 출력 예:
# P50 (opt 권장): 4
# P90 (max 기준): 16
# P99 (max 상한): 28
# 최댓값:         32
