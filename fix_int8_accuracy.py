import tensorrt as trt

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

def build_mixed_precision(onnx_path: str, engine_path: str,
                            sensitive_layers: list[str],
                            calib_dir: str) -> None:
    """
    민감한 레이어는 FP16으로 유지하고 나머지만 INT8로 설정합니다.
    sensitive_layers: INT8로 변환하지 않을 레이어 이름 목록.
    """
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network()
    config  = builder.create_builder_config()
    parser  = trt.OnnxParser(network, TRT_LOGGER)

    with open(onnx_path, "rb") as f:
        parser.parse(f.read())

    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 * 1024 ** 3)
    config.set_flag(trt.BuilderFlag.INT8)
    config.set_flag(trt.BuilderFlag.FP16)

    from calibration import CalibrationDataset  # 이전 챕터의 캘리브레이터
    config.int8_calibrator = CalibrationDataset(calib_dir, batch_size=32)

    # 민감한 레이어를 FP16으로 고정
    
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        if layer.name in sensitive_layers:
            layer.precision = trt.DataType.HALF
            layer.set_output_type(0, trt.DataType.HALF)
    

    serialized = builder.build_serialized_network(network, config)
    with open(engine_path, "wb") as f:
        f.write(serialized)
