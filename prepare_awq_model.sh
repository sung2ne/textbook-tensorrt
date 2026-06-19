
# 방법 1: HuggingFace에서 사전 양자화 모델 다운로드 (권장)
pip install huggingface_hub
python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='Qwen/Qwen2.5-32B-Instruct-AWQ',
    local_dir='./Qwen2.5-32B-Instruct-AWQ'
)
"

# 방법 2: 직접 AWQ 양자화 (VRAM 40GB+ 필요 — 서버에서 수행)
pip install autoawq
python -c "
from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer

model = AutoAWQForCausalLM.from_pretrained('Qwen/Qwen2.5-32B-Instruct')
tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-32B-Instruct')
quant_config = {
    'zero_point': True,
    'q_group_size': 128,
    'w_bit': 4,
    'version': 'GEMM',
}
model.quantize(tokenizer, quant_config=quant_config)
model.save_quantized('./Qwen2.5-32B-Instruct-AWQ')
tokenizer.save_pretrained('./Qwen2.5-32B-Instruct-AWQ')
"
