# Target 모델 빌드 시 Speculative Decoding 활성화


# Target 모델 (Llama-3 70B, TP=3)
trtllm-build \
  --checkpoint_dir ./llama3-70b-fp8-ckpt \
  --output_dir ./llama3-70b-target-engine \
  --tp_size 3 \
  --speculative_decoding_mode draft_tokens_external \
  --max_draft_len 6 \
  --max_batch_size 64 \
  --max_seq_len 8192

# Draft 모델 (Llama-3 8B, TP=1)
trtllm-build \
  --checkpoint_dir ./llama3-8b-fp8-ckpt \
  --output_dir ./llama3-8b-draft-engine \
  --tp_size 1 \
  --max_batch_size 64 \
  --max_seq_len 8192
