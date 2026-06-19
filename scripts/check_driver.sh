#!/bin/bash

echo "=== GPU 드라이버 정보 ==="
nvidia-smi --query-gpu=name,driver_version,cuda_version \
    --format=csv,noheader

echo ""
echo "=== 상세 버전 정보 ==="
nvidia-smi | head -10

# 출력 예:
# NVIDIA A100-SXM4-80GB, 550.54.14, 12.4
#
# +-----------------------------------------------------------------------------+
# | NVIDIA-SMI 550.54.14    Driver Version: 550.54.14    CUDA Version: 12.4    |
