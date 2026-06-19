# vLLM 동일 조건 벤치마크

# vLLM 서버 시작 (동일 하드웨어)
python3 -m vllm.entrypoints.openai.api_server \
  --model meta-llama/Meta-Llama-3-70B-Instruct \
  --tensor-parallel-size 4 \
  --dtype float8_e4m3fn \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --port 8080 &

# 벤치마크 실행
python3 benchmark_serving.py \
  --backend vllm \
  --model meta-llama/Meta-Llama-3-70B-Instruct \
  --num-prompts 1000 \
  --request-rate 50 \
  --input-len 512 \
  --output-len 256
