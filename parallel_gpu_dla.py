# GPU와 DLA를 동시에 실행하는 병렬 파이프라인

import tensorrt as trt
import numpy as np
import threading
import time

def load_engine(engine_path: str):
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    with open(engine_path, "rb") as f:
        return runtime.deserialize_cuda_engine(f.read())

def run_inference(engine, name: str, iterations: int = 100):
    """단일 엔진 추론 루프"""
    context = engine.create_execution_context()
    # 입력/출력 바인딩 설정 (간략화)
    results = []
    for i in range(iterations):
        start = time.perf_counter()
        context.execute_v2(bindings=[])  # 실제 bindings 필요
        elapsed = (time.perf_counter() - start) * 1000
        results.append(elapsed)
    avg_ms = sum(results) / len(results)
    print(f"[{name}] 평균 추론 시간: {avg_ms:.2f} ms")


# GPU 엔진 (FP16)과 DLA 엔진 병렬 실행
gpu_engine = load_engine("model_gpu_fp16.engine")
dla_engine = load_engine("model_dla0.engine")

t_gpu = threading.Thread(target=run_inference, args=(gpu_engine, "GPU"))
t_dla = threading.Thread(target=run_inference, args=(dla_engine, "DLA0"))

t_gpu.start()
t_dla.start()
t_gpu.join()
t_dla.join()
