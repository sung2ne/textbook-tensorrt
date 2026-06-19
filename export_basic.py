import torch
import torchvision.models as models

model = models.resnet50(weights="DEFAULT").eval()
dummy_input = torch.randn(1, 3, 224, 224)

torch.onnx.export(
    model,                    # PyTorch 모델 (eval 모드)
    dummy_input,              # 예제 입력
    "resnet50.onnx",         # 출력 파일
    opset_version=17,
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={
        "input": {0: "batch"},
        "output": {0: "batch"},
    },
)
