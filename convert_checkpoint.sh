# Llama 3 70B FP16 → FP8 체크포인트 변환


python3 -m tensorrt_llm.commands.convert_checkpoint \
  --model_dir ./Meta-Llama-3-70B-Instruct \
  --output_dir ./llama3-70b-fp8-ckpt \
  --dtype float16 \
  --use_fp8 \
  --tp_size 4 \
  --pp_size 1 \
  --workers 8


# 변환 결과 확인
du -sh ./llama3-70b-fp8-ckpt/
# 약 70GB (FP16 140GB의 절반)
