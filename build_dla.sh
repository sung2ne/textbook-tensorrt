# trtexec로 DLA 엔진 빌드

trtexec \
  --onnx=model.onnx \
  --saveEngine=model_dla0.engine \
  --fp16 \
  --useDLACore=0 \
  --allowGPUFallback \
  --verbose 2>&1 | grep -E "(DLA|GPU fallback|Layer)"
