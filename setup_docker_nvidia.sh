# daemon.json 작성 후 Docker 재시작
sudo systemctl restart docker

# GPU 접근 확인
docker run --rm --gpus all nvcr.io/nvidia/l4t-base:r36.4 nvidia-smi

# Jetson은 iGPU(통합 GPU)이므로 nvidia-smi 출력이 x86 서버와 다름
# 대신 tegrastats 활용
tegrastats --interval 1000
