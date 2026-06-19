"""ONNX 모델을 TensorRT 엔진으로 빌드"""
import tensorrt as trt
import sys

ONNX_PATH = "resnet50.onnx"
ENGINE_PATH = "resnet50.engine"
WORKSPACE_MB = 2048

logger = trt.Logger(trt.Logger.INFO)

# === 1단계: Network 정의 ===
builder = trt.Builder(logger)
network = builder.create_network()  # TRT 10.x: explicit batch가 기본 (EXPLICIT_BATCH 플래그 완전 제거됨)
parser = trt.OnnxParser(network, logger)
with open(ONNX_PATH, "rb") as f:
    if not parser.parse(f.read()):
        for i in range(parser.num_errors):
            print(parser.get_error(i))
        sys.exit(1)

print(f"네트워크 입력 수: {network.num_inputs}, 레이어 수: {network.num_layers}")

# === 2단계: Builder 설정 ===
config = builder.create_builder_config()
config.set_memory_pool_limit(
    trt.MemoryPoolType.WORKSPACE,
    WORKSPACE_MB * (1 << 20),
)
config.set_flag(trt.BuilderFlag.FP16)

# 동적 형상 프로파일 (batch 1~32)
profile = builder.create_optimization_profile()
profile.set_shape("input", (1, 3, 224, 224),
                          (8, 3, 224, 224),
                          (32, 3, 224, 224))
config.add_optimization_profile(profile)

# === 3단계: Engine 생성 + 직렬화 ===
print("빌드 시작...")
serialized = builder.build_serialized_network(network, config)
if serialized is None:
    print("빌드 실패")
    sys.exit(1)

with open(ENGINE_PATH, "wb") as f:
    f.write(serialized)
print(f"엔진 저장 완료: {ENGINE_PATH} ({len(serialized) / 1e6:.1f} MB)")
