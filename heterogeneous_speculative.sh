# A100을 Draft, H100을 Target으로 사용하는 Speculative Decoding


# GPU 0-1: A100 40G (Draft 모델 - Llama-3 8B)
# GPU 2-5: H100 80G (Target 모델 - Llama-3 70B, TP=4)

CUDA_VISIBLE_DEVICES=0,1 python3 start_draft_server.py \
  --engine_dir ./llama3-8b-draft-engine \
  --tp_size 2 \
  --port 8001 &

CUDA_VISIBLE_DEVICES=2,3,4,5 python3 -m tensorrt_llm.serve \
  --engine_dir ./llama3-70b-target-engine \
  --tp_size 4 \
  --draft_engine_host localhost \
  --draft_engine_port 8001 \
  --num_draft_tokens 4 \
  --port 8000
