# TensorRT-LLM Speculative Decoding 실행
from tensorrt_llm import LLM
from tensorrt_llm.llmapi import (
    KvCacheConfig,
    SpeculativeDecodingConfig,
    SpeculativeDecodingMode,
)


# Speculative Decoding 설정
spec_config = SpeculativeDecodingConfig(
    decoding_mode=SpeculativeDecodingMode.DRAFT_TOKENS_EXTERNAL,
    num_draft_tokens=4,   # Draft 모델이 생성할 토큰 수 (K)
    draft_model_dir="./llama3-8b-draft-engine",
)

# Target LLM 초기화 (Speculative Decoding 포함)
llm = LLM(
    model="./llama3-70b-target-engine",
    tensor_parallel_size=3,
    kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.85),
    speculative_decoding_config=spec_config,
)


prompts = [
    "TensorRT-LLM의 Speculative Decoding 원리를 자세히 설명해주세요.",
    "H100 GPU 클러스터에서 LLM 추론을 최적화하는 방법은?",
]

outputs = llm.generate(prompts)
for out in outputs:
    print(out.outputs[0].text[:100])
