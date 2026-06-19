# Llama 3 405B: 4노드 × 8GPU, TP=8, PP=4


trtllm-build \
  --checkpoint_dir ./llama3-405b-fp8-ckpt \
  --output_dir ./llama3-405b-engine \
  --tp_size 8 \
  --pp_size 4 \
  --max_batch_size 128 \
  --max_input_len 8192 \
  --max_seq_len 16384 \
  --max_num_tokens 65536 \
  --use_paged_context_fmha enable \
  --workers 32 \
  --strongly_typed


# world_size = tp_size * pp_size = 8 * 4 = 32 (GPU 수)
echo "빌드 완료: 32-GPU 엔진 (TP=8, PP=4)"
