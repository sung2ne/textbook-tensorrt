import tensorrt as trt

logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(
    1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
)
parser = trt.OnnxParser(network, logger)

with open("models/resnet50.onnx", "rb") as f:
    parser.parse(f.read())

config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)  # 4GB
config.set_flag(trt.BuilderFlag.FP16)


# 최적화 프로파일 1: 소형 배치 (실시간 API 요청)
profile_small = builder.create_optimization_profile()
profile_small.set_shape(
    "input",
    min=(1, 3, 224, 224),    # 최솟값: 단건 추론
    opt=(4, 3, 224, 224),    # 최적값: 트래픽 분석 결과 중간값
    max=(8, 3, 224, 224),    # 최댓값
)
config.add_optimization_profile(profile_small)

# 최적화 프로파일 2: 대형 배치 (비동기 처리)
profile_large = builder.create_optimization_profile()
profile_large.set_shape(
    "input",
    min=(8, 3, 224, 224),
    opt=(24, 3, 224, 224),   # 배치 프로세싱 기준값
    max=(32, 3, 224, 224),
)
config.add_optimization_profile(profile_large)


serialized_engine = builder.build_serialized_network(network, config)
with open("engines/resnet50_dynamic.trt", "wb") as f:
    f.write(serialized_engine)

print("엔진 빌드 완료: resnet50_dynamic.trt")
