python -m sglang.launch_server \
  --model-path meta-llama/Llama-3.1-70B-Instruct \
  --tp 8 \
  --dtype float16 \
  --context-length 8192 \
  --port 8002 \
  --enable-torch-compile
