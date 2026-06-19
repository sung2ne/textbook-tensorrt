python -m vllm.entrypoints.openai.api_server \
  --model meta-llama/Llama-3.1-70B-Instruct \
  --tensor-parallel-size 8 \
  --dtype float16 \
  --max-model-len 8192 \
  --max-num-seqs 128 \
  --gpu-memory-utilization 0.92 \
  --port 8001
