# 주의: CPU 오프로딩은 매우 느립니다. 참고용 코드입니다.
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Meta-Llama-3.1-70B-Instruct",
    torch_dtype=torch.float16,
    device_map="auto",        # GPU/CPU 자동 분산
    load_in_4bit=True,        # bitsandbytes INT4
    max_memory={0: "22GB", "cpu": "80GB"},
)
