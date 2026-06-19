"""타이밍 캐시를 사용한 빌드"""
import tensorrt as trt
import os

CACHE_PATH = "timing.cache"

logger = trt.Logger(trt.Logger.INFO)
builder = trt.Builder(logger)
config = builder.create_builder_config()

# 1) 캐시 로드 (있으면)
if os.path.exists(CACHE_PATH):
    with open(CACHE_PATH, "rb") as f:
        cache = config.create_timing_cache(f.read())
else:
    cache = config.create_timing_cache(b"")
config.set_timing_cache(cache, ignore_mismatch=False)

# ... network 구성 + 빌드 ...
serialized = builder.build_serialized_network(network, config)

# 2) 캐시 저장
with open(CACHE_PATH, "wb") as f:
    f.write(cache.serialize())
