import onnx

model = onnx.load("resnet50.onnx")
print(f"IR version: {model.ir_version}")
print(f"Opset: {model.opset_import[0].version}")
print(f"입력: {[i.name for i in model.graph.input]}")
print(f"출력: {[o.name for o in model.graph.output]}")
print(f"노드 수: {len(model.graph.node)}")
print(f"가중치 수: {len(model.graph.initializer)}")

# 모델 유효성 검사
onnx.checker.check_model(model)
