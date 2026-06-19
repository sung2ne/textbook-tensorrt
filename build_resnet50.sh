trtexec \
  --onnx=resnet50.onnx \
  --fp16 \
  --saveEngine=resnet50_fp16.engine \
  --minShapes=input:1x3x224x224 \
  --optShapes=input:8x3x224x224 \
  --maxShapes=input:32x3x224x224
