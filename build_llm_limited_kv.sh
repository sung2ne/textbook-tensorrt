trtllm-build \
  --checkpoint_dir ./ckpt \
  --output_dir ./engine \
  --max_batch_size 16 \
  --max_num_tokens 8192 \   # 최대 KV Cache 토큰 수 제한
  --kv_cache_type paged \
  --paged_kv_cache_tokens_per_block 64
