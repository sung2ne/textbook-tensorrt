import modelopt.torch.quantization as mtq

# 양자화 설정 (INT8 W/A)
config = mtq.INT8_DEFAULT_CFG

# 모델에 fake quantize 노드 삽입
model = mtq.quantize(model, config, forward_loop=calib_forward)

# QAT 학습 (few-shot, 1-3 epoch)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
for epoch in range(3):
    for x, y in dataloader:
        ...

# ONNX export (QDQ 노드 포함)
import torch.onnx
torch.onnx.export(model, dummy_input, "model_qat.onnx", opset_version=17)
