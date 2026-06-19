# DeepStream 호환 YOLOv8 TensorRT 엔진 빌드

import tensorrt as trt

logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network()
parser = trt.OnnxParser(network, logger)
config = builder.create_builder_config()

config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
config.set_flag(trt.BuilderFlag.INT8)

# DeepStream은 고정 배치 크기를 선호함
profile = builder.create_optimization_profile()
profile.set_shape("images", (4, 3, 640, 640), (4, 3, 640, 640), (4, 3, 640, 640))
config.add_optimization_profile(profile)

with open("yolov8n.onnx", "rb") as f:
    parser.parse(f.read())

# INT8 Calibrator 설정 (생략 — 이전 챕터 참조)

serialized = builder.build_serialized_network(network, config)
with open("yolov8n_b4_int8.engine", "wb") as f:
    f.write(serialized)
