# tegrastats 출력을 파싱해 전력 데이터 추출

import subprocess
import re
import time

def get_power_watts():
    """tegrastats에서 GPU+CPU 전력을 읽어 반환"""
    result = subprocess.run(
        ["sudo", "tegrastats", "--interval", "100", "--stop"],
        capture_output=True, text=True, timeout=2
    )
    line = result.stdout.strip().split("\n")[-1]

    # VDD_CPU_GPU_CV 파싱
    match = re.search(r"VDD_CPU_GPU_CV\s+(\d+)mW", line)
    if match:
        return int(match.group(1)) / 1000.0  # W 단위로 변환
    return None

# 10초간 전력 평균 측정
samples = []
for _ in range(10):
    w = get_power_watts()
    if w:
        samples.append(w)
    time.sleep(1)

if samples:
    print(f"평균 전력: {sum(samples)/len(samples):.2f} W")
    print(f"최대 전력: {max(samples):.2f} W")
