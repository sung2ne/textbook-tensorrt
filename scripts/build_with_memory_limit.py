import tensorrt as trt

config = builder.create_builder_config()


# 워크스페이스 메모리 상한: 빌드 시 알고리즘 탐색에 사용
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)  # 2GB

# 타일드 캐싱 메모리 풀 (TensorRT 10.x 신기능)
config.set_memory_pool_limit(trt.MemoryPoolType.TACTIC_DRAM, 4 << 30)  # 4GB

# 실행 컨텍스트 메모리 상한 (런타임 시 적용)
config.set_memory_pool_limit(trt.MemoryPoolType.TACTIC_SHARED_MEMORY, 64 << 20)  # 64MB
