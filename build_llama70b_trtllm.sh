
# 1. 모델 가중치 다운로드 (HuggingFace → TRT-LLM 포맷 변환)
python3 /opt/tensorrt_llm/examples/llama/convert_checkpoint.py \
  --model_dir ./Llama-3.1-70B-Instruct \
  --output_dir ./llama70b_ckpt \
  --dtype float16 \
  --use_fp8 \
  --fp8_kv_cache \
  --calib_dataset cnn_dailymail \
  --calib_size 512 \
  --tp_size 8

# 2. TRT-LLM 엔진 빌드
trtllm-build \
  --checkpoint_dir ./llama70b_ckpt \
  --output_dir ./llama70b_engine \
  --gemm_plugin float16 \
  --gpt_attention_plugin float16 \
  --max_batch_size 128 \
  --max_input_len 4096 \
  --max_seq_len 8192 \
  --max_num_tokens 16384 \
  --kv_cache_type paged \
  --context_fmha enable \
  --workers 8
