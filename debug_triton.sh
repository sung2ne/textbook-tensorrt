
# 1. config.pbtxt 자동 생성 (권장)
perf_analyzer \
  --model-name my_model \
  --model-version 1 \
  --url localhost:8000 \
  --protocol http \
  --shape input__0:1,3,224,224 \
  --verbose-csv

# 2. 엔진의 실제 입출력 확인
python3 - <<'EOF'
import tensorrt as trt
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
with open("model.plan", "rb") as f:
    engine = trt.Runtime(TRT_LOGGER).deserialize_cuda_engine(f.read())
for i in range(engine.num_io_tensors):
    name  = engine.get_tensor_name(i)
    shape = engine.get_tensor_shape(name)
    dtype = engine.get_tensor_dtype(name)
    mode  = engine.get_tensor_mode(name)
    print(f"  {mode.name:6s} | {name:30s} | {shape} | {dtype}")
EOF
