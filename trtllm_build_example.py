from tensorrt_llm.llmapi import LLM, BuildConfig

# 1) 체크포인트 변환 (HF → TRT-LLM 체크포인트)
# 명령행: python convert_checkpoint.py --model_dir ./Llama-3.1-8B --output_dir ./checkpoint

# 2) 빌드
llm = LLM(
    model="meta-llama/Llama-3.1-8B-Instruct",
    build_config=BuildConfig(
        max_batch_size=32,
        max_input_len=4096,
        max_seq_len=8192,
    ),
    dtype="float16",
)
# 첫 호출 시 .engine 파일 생성 (Llama 8B 약 8분)
