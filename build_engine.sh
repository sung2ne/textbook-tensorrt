# Llama 3 70B TensorRT-LLM 엔진 빌드 (H100 4장, TP=4)


trtllm-build \
  --checkpoint_dir ./llama3-70b-fp8-ckpt \
  --output_dir ./llama3-70b-engine \
  --tp_size 4 \
  --pp_size 1 \
  --max_batch_size 128 \
  --max_input_len 4096 \
  --max_seq_len 8192 \
  --max_num_tokens 65536 \
  --use_paged_context_fmha enable \
  --context_fmha enable \
  --paged_kv_cache enable \
  --max_beam_width 1 \
  --workers 4 \
  --strongly_typed \
  2>&1 | tee build.log


# 빌드 시간: 약 45-60분
# 엔진 크기: 약 35GB (TP 샤드 4개 × ~8.75GB)
echo "빌드 완료. 엔진 크기:"
du -sh ./llama3-70b-engine/
