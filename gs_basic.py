import onnx_graphsurgeon as gs
import onnx

# 로드
graph = gs.import_onnx(onnx.load("model.onnx"))
print(f"노드: {len(graph.nodes)}, 입력: {graph.inputs}, 출력: {graph.outputs}")

# 정리 (사용 안 되는 노드 제거 + 위상 정렬)
graph.cleanup().toposort()

# 저장
onnx.save(gs.export_onnx(graph), "model_modified.onnx")
