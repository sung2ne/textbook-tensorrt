#!/bin/bash

# 기본 프로파일 (커널 + 메모리 복사)
nsys profile \
    --output=/tmp/trt_profile \
    --trace=cuda,nvtx,osrt \
    --capture-range=cudaProfilerApi \
    --stats=true \
    python scripts/run_inference.py --iterations 100

# 상세 프로파일 (CUDA API 포함)
nsys profile \
    --output=/tmp/trt_detailed \
    --trace=cuda,cudnn,cublas,nvtx \
    --gpu-metrics-frequency=10000 \
    python scripts/run_inference.py --iterations 100
