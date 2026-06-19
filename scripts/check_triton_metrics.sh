# Triton 메트릭 엔드포인트 확인
curl -s http://localhost:8002/metrics | head -40

# 주요 메트릭 확인
curl -s http://localhost:8002/metrics | grep -E \
    "nv_inference_request_success|nv_gpu_utilization|nv_gpu_memory_used"
