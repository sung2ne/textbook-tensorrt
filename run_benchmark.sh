
# ONNX를 FP16 엔진으로 변환하면서 동시에 벤치마크
trtexec \
  --onnx=resnet50.onnx \
  --fp16 \
  --warmUp=5000 \
  --iterations=10000 \
  --avgRuns=100 \
  --percentile=95,99 \
  --saveEngine=resnet50_fp16.engine \
  --exportTimes=times.json \
  | tee benchmark_log.txt

# 이미 빌드된 엔진 벤치마크
trtexec \
  --loadEngine=resnet50_fp16.engine \
  --warmUp=5000 \
  --iterations=10000 \
  --avgRuns=100 \
  --percentile=95,99
