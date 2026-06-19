# Ubuntu 22.04 기준

# 1. 현재 드라이버 제거
sudo apt-get purge nvidia-* libnvidia-*

# 2. NVIDIA 저장소 추가
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update

# 3. 드라이버 설치 (TensorRT 10.x용: 550.x 이상)
sudo apt-get install -y nvidia-driver-550

# 4. 재부팅
sudo reboot

# 5. 확인
nvidia-smi
