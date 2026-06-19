# Llama 3 70B: TP=4, PP=1 (4-GPU 단일 노드)

trtllm-build \
  --checkpoint_dir ./llama3-70b-fp8-ckpt \
  --output_dir ./llama3-70b-engine \
  --tp_size 4 \
  --pp_size 1 \
  --max_batch_size 32 \
  --max_input_len 4096 \
  --max_seq_len 8192 \
  --workers 4


# 8-GPU 2노드: TP=4, PP=2
trtllm-build \
  --checkpoint_dir ./llama3-70b-fp8-ckpt \
  --output_dir ./llama3-70b-engine-8gpu \
  --tp_size 4 \
  --pp_size 2 \
  --max_batch_size 64 \
  --max_input_len 4096 \
  --max_seq_len 8192 \
  --workers 8
