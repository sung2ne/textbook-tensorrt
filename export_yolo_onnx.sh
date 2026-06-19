
# Ultralytics CLI로 ONNX 변환
yolo export \
  model=yolov8n.pt \
  format=onnx \
  imgsz=640 \
  opset=17 \
  simplify=True

# 출력: yolov8n.onnx
