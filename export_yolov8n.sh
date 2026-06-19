# YOLOv8n → ONNX 변환 (호스트 PC 또는 Jetson에서)

pip install ultralytics
python3 -c "
from ultralytics import YOLO
model = YOLO('yolov8n.pt')
model.export(format='onnx', imgsz=640, opset=17, simplify=True)
print('ONNX 변환 완료: yolov8n.onnx')
"
