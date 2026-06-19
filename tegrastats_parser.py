# tegrastats 출력을 파싱해 딕셔너리로 반환

import subprocess
import re
import time
from typing import Optional

def parse_tegrastats_line(line: str) -> dict:
    """tegrastats 한 줄을 파싱해 주요 지표를 딕셔너리로 반환"""
    result = {}

    # RAM 사용량
    ram_match = re.search(r"RAM (\d+)/(\d+)MB", line)
    if ram_match:
        result["ram_used_mb"] = int(ram_match.group(1))
        result["ram_total_mb"] = int(ram_match.group(2))
        result["ram_pct"] = round(result["ram_used_mb"] / result["ram_total_mb"] * 100, 1)

    # GPU 사용률
    gpu_match = re.search(r"GR3D_FREQ (\d+)%", line)
    if gpu_match:
        result["gpu_pct"] = int(gpu_match.group(1))

    # 전력 (VDD_CPU_GPU_CV)
    power_match = re.search(r"VDD_CPU_GPU_CV (\d+)mW", line)
    if power_match:
        result["power_mw"] = int(power_match.group(1))

    # 온도 (Tj = junction temperature)
    temp_match = re.search(r"tj@([\d.]+)C", line)
    if temp_match:
        result["temp_c"] = float(temp_match.group(1))

    return result

def continuous_monitor(interval_sec: float = 1.0):
    """tegrastats 지속 모니터링 제너레이터"""
    proc = subprocess.Popen(
        ["sudo", "tegrastats", "--interval", str(int(interval_sec * 1000))],
        stdout=subprocess.PIPE, text=True
    )
    try:
        for line in proc.stdout:
            yield parse_tegrastats_line(line.strip())
    finally:
        proc.terminate()

# 사용 예시
for metrics in continuous_monitor(interval_sec=2.0):
    print(f"GPU: {metrics.get('gpu_pct', 0)}% | "
          f"RAM: {metrics.get('ram_pct', 0)}% | "
          f"전력: {metrics.get('power_mw', 0)/1000:.1f}W | "
          f"온도: {metrics.get('temp_c', 0):.1f}°C")
