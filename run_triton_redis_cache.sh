docker run --rm --gpus all \
  -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  -v $(pwd)/model_repository:/models \
  nvcr.io/nvidia/tritonserver:25.03-py3 \
  tritonserver \
    --model-repository=/models \
    --cache-config redis,host=redis-host,port=6379,size=4294967296
