import tensorrt as trt

logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network()
parser = trt.OnnxParser(network, logger)
config = builder.create_builder_config()

# DLA 설정

# DLA 코어 0번 사용 (AGX Orin은 0, 1 사용 가능)
config.default_device_type = trt.DeviceType.DLA
config.DLA_core = 0

# DLA가 지원하지 않는 레이어는 GPU로 자동 폴백
config.set_flag(trt.BuilderFlag.GPU_FALLBACK)

# DLA는 FP16 또는 INT8만 지원
config.set_flag(trt.BuilderFlag.FP16)


# ONNX 모델 파싱
with open("model.onnx", "rb") as f:
    parser.parse(f.read())

# 엔진 빌드
serialized_engine = builder.build_serialized_network(network, config)

with open("model_dla.engine", "wb") as f:
    f.write(serialized_engine)

print("DLA 엔진 빌드 완료")
