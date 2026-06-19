# 전체 환경 검증 스크립트

import sys
print(f"Python: {sys.version}")

try:
    import tensorrt as trt
    print(f"TensorRT: {trt.__version__}")
except ImportError as e:
    print(f"TensorRT import 실패: {e}")

try:
    import pycuda.driver as cuda
    import pycuda.autoinit
    device = cuda.Device(0)
    print(f"CUDA Device: {device.name()}")
    attrs = device.get_attributes()
    sm_major = attrs[cuda.device_attribute.COMPUTE_CAPABILITY_MAJOR]
    sm_minor = attrs[cuda.device_attribute.COMPUTE_CAPABILITY_MINOR]
    print(f"Compute Capability: {sm_major}.{sm_minor}")
except Exception as e:
    print(f"PyCUDA 초기화 실패: {e}")

try:
    import onnxruntime as ort
    providers = ort.get_available_providers()
    print(f"ONNX Runtime providers: {providers}")
except ImportError:
    print("onnxruntime 미설치")
