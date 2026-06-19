# 여러 Jetson의 상태를 한 번에 확인하는 스크립트

#!/bin/bash
JETSONS=("jetson-robot-1" "jetson-robot-2" "jetson-robot-3")

for host in "${JETSONS[@]}"; do
    echo "=== $host ==="
    ssh -o ConnectTimeout=5 "$host" \
        "tegrastats --interval 100 --stop 2>/dev/null | tail -1 | grep -oP 'VDD_CPU_GPU_CV \K\d+' | awk '{print \$1/1000 \"W\"}'" \
        2>/dev/null || echo "접속 불가"
done
