import tensorrt as trt

print(f"TensorRT 버전: {trt.__version__}")

# CUDA 버전 확인
import subprocess
result = subprocess.run(["nvcc", "--version"], capture_output=True, text=True)
print(result.stdout)
