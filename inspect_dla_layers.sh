# trtexec로 레이어 배정 로그 확인

trtexec \
  --onnx=yolov8n.onnx \
  --fp16 \
  --useDLACore=0 \
  --allowGPUFallback \
  --exportLayerInfo=layer_info.json \
  --verbose 2>&1 | grep -E "DLA|GPU" | head -40
