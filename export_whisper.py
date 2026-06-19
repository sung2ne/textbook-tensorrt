import torch
from transformers import WhisperForConditionalGeneration

model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-base").eval()

# 1) Encoder export
encoder_inputs = (torch.randn(1, 80, 3000),)
torch.onnx.export(
    model.model.encoder, encoder_inputs,
    "whisper_encoder.onnx",
    opset_version=17,
    input_names=["mel"],
    output_names=["enc_out"],
    dynamic_axes={"mel": {0: "batch"}, "enc_out": {0: "batch"}},
)

# 2) Decoder export (더 복잡, KV Cache 처리)
# TRT-LLM 사용을 권장
