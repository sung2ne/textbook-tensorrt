"""Triton 서버에서 모델을 재시작 없이 교체하는 스크립트."""
import tritonclient.http as httpclient
import time

client = httpclient.InferenceServerClient("localhost:8000")


def load_model(model_name: str, version: str = ""):
    """모델을 Triton에 로드."""
    client.load_model(model_name)
    # 모델이 READY 상태가 될 때까지 대기
    for attempt in range(30):
        if client.is_model_ready(model_name):
            print(f"모델 '{model_name}' 로드 완료")
            return
        time.sleep(1)
    raise RuntimeError(f"모델 '{model_name}' 로드 타임아웃")

def unload_model(model_name: str):
    """모델을 Triton에서 언로드."""
    client.unload_model(model_name)
    print(f"모델 '{model_name}' 언로드 완료")

def swap_model(old_model: str, new_model: str):
    """무중단 모델 교체: 새 모델 로드 후 구 모델 언로드."""
    print(f"새 모델 로드 중: {new_model}")
    load_model(new_model)
    print(f"트래픽 전환 후 구 모델 언로드: {old_model}")
    unload_model(old_model)
    print("핫스왑 완료.")

# 사용 예: PyTorch 모델 → TensorRT 모델
swap_model("resnet50_pytorch", "resnet50_trt")
