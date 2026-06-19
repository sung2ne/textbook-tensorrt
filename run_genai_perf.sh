
# TensorRT-LLM Triton 서버 실행 가정
# genai-perf로 처리량·지연 측정

pip install genai-perf  # NVIDIA Triton SDK 포함


genai-perf profile \
  --model llama-3.1-70b \
  --tokenizer meta-llama/Llama-3.1-70B-Instruct \
  --url localhost:8000 \
  --service-kind triton \
  --backend tensorrtllm \
  --num-prompts 1000 \
  --concurrency 128 \
  --synthetic-input-tokens-mean 128 \
  --synthetic-input-tokens-stddev 16 \
  --output-tokens-mean 128 \
  --output-tokens-stddev 16 \
  --measurement-interval 60000 \
  --profile-export-file llama70b_results.json \
  2>&1 | tee genai_perf_log.txt


# vLLM 서버 측정 (OpenAI 호환 엔드포인트)
genai-perf profile \
  --model llama-3.1-70b \
  --tokenizer meta-llama/Llama-3.1-70B-Instruct \
  --url localhost:8001 \
  --service-kind openai \
  --endpoint chat/completions \
  --num-prompts 1000 \
  --concurrency 128 \
  --synthetic-input-tokens-mean 128 \
  --synthetic-input-tokens-stddev 16 \
  --output-tokens-mean 128 \
  --output-tokens-stddev 16
