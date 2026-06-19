# Speculative Decoding 처리량 벤치마크


# 4-GPU: Draft(GPU0) + Target(GPU1-3) 분리 배치
CUDA_VISIBLE_DEVICES=0,1,2,3 \
python3 -m tensorrt_llm.benchmarks.benchmark \
  --engine_dir ./llama3-70b-target-engine \
  --draft_engine_dir ./llama3-8b-draft-engine \
  --num_draft_tokens 4 \
  --max_batch_size 32 \
  --max_input_len 1024 \
  --max_output_len 512 \
  --warm_up 10 \
  --num_runs 100 \
  --report_acceptance_rate
