# Triton 서버 시작


mpirun --np 4 \
  /opt/tritonserver/bin/tritonserver \
    --model-repo /models \
    --log-verbose=0 \
    --http-port 8000 \
    --grpc-port 8001 \
    --metrics-port 8002
