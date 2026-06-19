# Triton + TensorRT-LLM 운영 모니터링 핵심 지표

TRITON_METRICS_URL = "http://localhost:8002/metrics"

KEY_METRICS = {
    # 처리량
    "nv_trt_llm_request_metrics_active_request_count":
        "현재 처리 중인 요청 수",
    "nv_trt_llm_request_metrics_scheduled_request_count":
        "In-flight Batching에서 활성 요청 수",
    "nv_trt_llm_kv_cache_block_metrics_used_kv_cache_block_count":
        "사용 중인 KV Cache 블록 수",
    "nv_trt_llm_kv_cache_block_metrics_free_kv_cache_block_count":
        "여유 KV Cache 블록 수",
    "nv_inference_request_success":
        "성공한 요청 총 수",
    "nv_inference_request_duration_us":
        "요청 처리 시간 (마이크로초)",
}


# Prometheus + Grafana 연동 시
# Grafana 대시보드에서 핵심 알람 설정:
# - KV Cache 사용률 > 95%: 요청 큐 급증 경고
# - TTFT p99 > 2000ms: 성능 저하 경고
# - 활성 요청 수 > max_batch_size: 오버로드 경고
