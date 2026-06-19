import subprocess
import re

def get_driver_version():
    """nvidia-smi에서 드라이버 버전 추출."""
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        capture_output=True, text=True
    )
    return result.stdout.strip()

def check_trt_cuda():
    """TensorRT와 CUDA 버전 확인."""
    import tensorrt as trt
    import ctypes

    ctypes.cdll.LoadLibrary("libcudart.so")
    cuda_ver = ctypes.c_int()
    ctypes.cdll.LoadLibrary("libcudart.so").cudaRuntimeGetVersion(
        ctypes.byref(cuda_ver)
    )
    major = cuda_ver.value // 1000
    minor = (cuda_ver.value % 1000) // 10

    print(f"TensorRT 버전:   {trt.__version__}")
    print(f"CUDA 런타임:     {major}.{minor}")
    print(f"호스트 드라이버: {get_driver_version()}")

check_trt_cuda()
