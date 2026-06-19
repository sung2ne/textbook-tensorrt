# DeepStream 7.x 컨테이너 Pull 및 실행

docker pull nvcr.io/nvidia/deepstream:7.1-triton-multiarch

docker run --rm -it \
  --runtime=nvidia \
  --gpus all \
  --net=host \
  -v /tmp:/tmp \
  nvcr.io/nvidia/deepstream:7.1-triton-multiarch \
  deepstream-app --version
