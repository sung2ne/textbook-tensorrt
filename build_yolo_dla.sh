trtexec \
  --onnx=yolov8n.onnx \
  --int8 \
  --fp16 \
  --saveEngine=yolov8n_dla.engine \
  --useDLACore=0 \
  --allowGPUFallback \
  --calib=yolov8n_calib.cache
