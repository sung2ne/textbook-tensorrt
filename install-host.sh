#!/usr/bin/env bash
set -euo pipefail

# 1) NVIDIA 드라이버 (Ubuntu 22.04/24.04 기준)
sudo apt update
sudo apt install -y nvidia-driver-555  # CUDA 12.4 이상 호환

# 2) Docker + NVIDIA Container Toolkit
curl -fsSL https://get.docker.com | sudo bash
distribution=$(. /etc/os-release; echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
    sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt update && sudo apt install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# 3) 검증
docker run --rm --gpus all nvcr.io/nvidia/tensorrt:25.03-py3 trtexec --help | head -3
