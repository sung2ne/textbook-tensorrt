from tensorrt_llm.runtime import ModelRunnerCpp


runner = ModelRunnerCpp.from_dir(
    engine_dir="./llama_engine",
    rank=0,
    max_batch_size=32,
    max_input_len=4096,
    max_output_len=4096,
    kv_cache_free_gpu_mem_fraction=0.6,   # 기본 0.9 → 0.6으로 낮춤
    enable_chunked_context=True,           # 긴 컨텍스트를 청크로 분리
)
