
# 1. AWQ 체크포인트를 TRT-LLM 포맷으로 변환
python3 /opt/tensorrt_llm/examples/qwen/convert_checkpoint.py \
  --model_dir ./Qwen2.5-32B-Instruct-AWQ \
  --output_dir ./qwen32b_trtllm_ckpt \
  --dtype float16 \
  --use_weight_only \
  --weight_only_precision int4_awq \
  --tp_size 1

# 2. TRT-LLM 엔진 빌드

trtllm-build \
  --checkpoint_dir ./qwen32b_trtllm_ckpt \
  --output_dir ./qwen32b_engine \
  --gemm_plugin float16 \
  --gpt_attention_plugin float16 \
  --max_batch_size 4 \
  --max_input_len 4096 \
  --max_seq_len 8192 \
  --max_num_tokens 8192 \
  --kv_cache_type paged \
  --context_fmha enable \
  --strongly_typed
