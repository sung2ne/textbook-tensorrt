#!/bin/bash

echo "1. GPU 메모리 현황"
nvidia-smi --query-gpu=name,memory.used,memory.free,memory.total \
    --format=csv

echo ""
echo "2. GPU 프로세스별 메모리 사용"
nvidia-smi --query-compute-apps=pid,used_memory,name \
    --format=csv

echo ""
echo "3. 시스템 스왑 사용 (GPU 메모리 부족 시 영향)"
free -h

echo ""
echo "4. TensorRT 런타임 설정 확인"
python -c "import tensorrt as trt; print(f'TRT {trt.__version__}')"
