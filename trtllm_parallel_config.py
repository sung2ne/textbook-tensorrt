from tensorrt_llm import LLM
from tensorrt_llm.llmapi import BuildConfig, KvCacheConfig


# TP=4, PP=1 설정으로 Llama 3 70B 로드
llm = LLM(
    model="./llama3-70b-fp8-ckpt",
    tensor_parallel_size=4,
    pipeline_parallel_size=1,
    dtype="float16",
    build_config=BuildConfig(
        max_batch_size=32,
        max_seq_len=8192,
    ),
    kv_cache_config=KvCacheConfig(
        free_gpu_memory_fraction=0.9,
    ),
)


outputs = llm.generate(["TensorRT-LLM의 분산 추론 원리를 설명해주세요."])
print(outputs[0].outputs[0].text)
