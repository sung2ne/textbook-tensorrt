# 호스트 PC에서 arm64 에뮬레이션 빌드 설정 (Docker buildx)

# QEMU 설치
sudo apt-get install -y qemu-user-static

# buildx 설정
docker buildx create --name jetson-builder --use
docker buildx inspect --bootstrap

# arm64 이미지 빌드
docker buildx build \
  --platform linux/arm64 \
  --load \
  -t my-trt-app:arm64 \
  -f Dockerfile.jetson .
