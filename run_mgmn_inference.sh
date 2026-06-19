# 2노드 × 4GPU = 8프로세스: TP=4, PP=2

# hosts 파일 (각 노드의 hostname과 GPU 수)
cat > hosts.txt << 'EOF'
node0 slots=4
node1 slots=4
EOF


# mpirun으로 TensorRT-LLM 서버 실행
mpirun \
  --np 8 \
  --hostfile hosts.txt \
  --mca btl_tcp_if_include eth1 \
  --mca oob_tcp_if_include eth1 \
  -x NCCL_IB_HCA=mlx5_0 \
  -x NCCL_SOCKET_IFNAME=eth1 \
  python3 -m tensorrt_llm.serve \
    --engine_dir ./llama3-70b-engine-8gpu \
    --tp_size 4 \
    --pp_size 2 \
    --max_batch_size 64 \
    --port 8000
