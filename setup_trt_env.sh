# Jetson 장치 직접 설치

# JetPack 6.x에 기본 포함된 패키지 (재설치 불필요)
# - tensorrt, tensorrt-libs, tensorrt-dev
# - python3-tensorrt, onnx, onnxruntime-gpu

# pip로 추가 패키지 설치
pip3 install --upgrade pip
pip3 install pycuda

# onnxruntime-gpu (Jetson 전용 휠)
pip3 install onnxruntime-gpu --extra-index-url https://pypi.ngc.nvidia.com
