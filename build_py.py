import tensorrt as trt

def build_engine(onnx_path, engine_path, fp16=True, workspace_gb=2):
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network()  # TRT 10.x: EXPLICIT_BATCH 플래그 제거됨
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(parser.get_error(i))
            return None

    config = builder.create_builder_config()
    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    profile = builder.create_optimization_profile()
    profile.set_shape("input", (1, 3, 224, 224),
                              (8, 3, 224, 224),
                              (32, 3, 224, 224))
    config.add_optimization_profile(profile)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        return None

    with open(engine_path, "wb") as f:
        f.write(serialized)
    return serialized

if __name__ == "__main__":
    build_engine("resnet50.onnx", "resnet50.engine")
