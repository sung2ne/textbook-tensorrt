import onnxruntime as ort

# TensorRT를 EP로 등록
providers = [
    ("TensorrtExecutionProvider", {
        "trt_fp16_enable": True,
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": "./cache",
    }),
    "CUDAExecutionProvider",
    "CPUExecutionProvider",
]
session = ort.InferenceSession("model.onnx", providers=providers)

# 추론
outputs = session.run(None, {"input": input_array})
