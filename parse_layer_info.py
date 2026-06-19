# layer_info.json 파싱 후 DLA/GPU 레이어 분류

import json

with open("layer_info.json") as f:
    info = json.load(f)

dla_layers = []
gpu_layers = []

for layer in info.get("Layers", []):
    device = layer.get("Device", "GPU")
    name = layer.get("Name", "")
    if "DLA" in device:
        dla_layers.append(name)
    else:
        gpu_layers.append(name)

print(f"DLA 레이어: {len(dla_layers)}개")
print(f"GPU 레이어: {len(gpu_layers)}개")
print(f"DLA 비율: {len(dla_layers) / (len(dla_layers) + len(gpu_layers)) * 100:.1f}%")
