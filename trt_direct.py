import tensorrt as trt

logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network()  # TRT 10.x: EXPLICIT_BATCH 플래그 제거됨
parser = trt.OnnxParser(network, logger)
with open("model.onnx", "rb") as f:
    parser.parse(f.read())
config = builder.create_builder_config()
config.set_flag(trt.BuilderFlag.FP16)
serialized = builder.build_serialized_network(network, config)
with open("model.engine", "wb") as f:
    f.write(serialized)

# 런타임
runtime = trt.Runtime(logger)
engine = runtime.deserialize_cuda_engine(serialized)
context = engine.create_execution_context()
# context.execute_async_v3(stream_handle)...
