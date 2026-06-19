import requests

resp = requests.get("http://localhost:8002/metrics").text

def extract(metric_name: str, model: str = "resnet50") -> float:
    for line in resp.splitlines():
        if metric_name in line and model in line and not line.startswith("#"):
            return float(line.split()[-1])
    return 0.0

total    = extract("nv_inference_request_duration_us")
queue    = extract("nv_inference_queue_duration_us")
infer    = extract("nv_inference_compute_infer_duration_us")
count    = extract("nv_inference_request_success")

if count > 0:
    print(f"요청 수: {count:.0f}")
    print(f"평균 전체 레이턴시:  {total/count/1000:.2f} ms")
    print(f"  평균 큐 대기:      {queue/count/1000:.2f} ms")
    print(f"  평균 GPU 추론:     {infer/count/1000:.2f} ms")

    queue_ratio = queue / total * 100 if total > 0 else 0
    infer_ratio = infer / total * 100 if total > 0 else 0

    print(f"\n병목 분석:")
    print(f"  큐 비율:  {queue_ratio:.1f}%")
    print(f"  추론 비율: {infer_ratio:.1f}%")

    if queue_ratio > 50:
        print("→ 큐 대기가 병목. instance_group count 증가 또는 동적 배치 조정 권장")
    elif infer_ratio > 70:
        print("→ GPU 추론이 병목. 정밀도 낮추기(FP16→INT8) 또는 엔진 최적화 권장")
