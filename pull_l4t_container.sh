# L4T TensorRT 컨테이너 Pull

docker pull nvcr.io/nvidia/l4t-tensorrt:10.6-trt10

# 컨테이너 실행 (GPU 접근 허용)
docker run --rm -it \
  --runtime=nvidia \
  --gpus all \
  -v /tmp:/tmp \
  nvcr.io/nvidia/l4t-tensorrt:10.6-trt10 \
  python3 -c "import tensorrt as trt; print(trt.__version__)"
