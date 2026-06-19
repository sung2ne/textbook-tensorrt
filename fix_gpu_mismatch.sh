
# 방법 1: 대상 GPU에서 직접 재빌드
trtexec \
  --onnx=model.onnx \
  --fp16 \
  --saveEngine=model_v100.engine  # V100에서 실행

# 방법 2: Hardware Compatibility Level 설정 (TRT 10.x)
# 여러 Ampere 세대(A100, A10, A30) 간 호환성 허용
trtexec \
  --onnx=model.onnx \
  --fp16 \
  --hardwareCompatibilityLevel=ampere+ \
  --saveEngine=model_ampere_compat.engine
