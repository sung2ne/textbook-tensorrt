import tensorrt as trt

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

def build_with_workspace(onnx_path: str, engine_path: str,
                          workspace_gb: int = 4) -> None:
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network()
    config  = builder.create_builder_config()
    parser  = trt.OnnxParser(network, TRT_LOGGER)

    with open(onnx_path, "rb") as f:
        parser.parse(f.read())

    # 워크스페이스 크기 조정 (빌드 OOM 해결)
    
    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE,
        workspace_gb * (1024 ** 3)  # GB → bytes
    )
    
    serialized = builder.build_serialized_network(network, config)
    with open(engine_path, "wb") as f:
        f.write(serialized)
