import onnxruntime as ort


def create_ort_with_trt_ep(onnx_path: str) -> ort.InferenceSession:
    """TensorRT EP를 우선 사용하고, 미지원 레이어는 CUDA EP로 폴백."""
    providers = [
        ("TensorrtExecutionProvider", {
            "device_id": 0,
            "trt_max_workspace_size": 4 * 1024 ** 3,
            "trt_fp16_enable": True,
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": "./trt_cache",
            "trt_force_sequential_engine_build": False,
        }),
        ("CUDAExecutionProvider", {"device_id": 0}),
    ]
    return ort.InferenceSession(onnx_path, providers=providers)
