# JetPack OTA 업데이트 (Jetson에서 실행)

# NVIDIA OTA 저장소 등록 (JetPack 6.x)
sudo apt-get update
sudo apt-get install -y nvidia-jetpack

# 특정 패키지만 업데이트
sudo apt-get install --only-upgrade tensorrt nvidia-cuda-dev
