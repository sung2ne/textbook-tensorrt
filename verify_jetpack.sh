# Jetson 장치에서 실행

# JetPack 버전 확인
cat /etc/nv_tegra_release
# 예: # R36 (release), REVISION: 5.0, GCID: 40890688

# 또는 dpkg로 확인
dpkg -l | grep nvidia-jetpack

# CUDA 버전 확인
nvcc --version

# TensorRT 버전 확인
python3 -c "import tensorrt as trt; print(trt.__version__)"

# cuDNN 버전 확인
dpkg -l | grep libcudnn
