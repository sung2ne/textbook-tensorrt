import tensorrt as trt
import numpy as np
import os
import pycuda.driver as cuda  # cuda.mem_alloc, cuda.memcpy_htod 사용
import pycuda.autoinit              # CUDA 컨텍스트 자동 초기화

class MyCalibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self, dataloader, cache_file, batch_size=8):
        super().__init__()
        self.cache_file = cache_file
        self.dataloader = iter(dataloader)
        self.batch_size = batch_size
        # GPU 버퍼 사전 할당
        self.device_input = cuda.mem_alloc(
            batch_size * 3 * 224 * 224 * 4  # FP32
        )

    def get_batch_size(self):
        return self.batch_size

    def get_batch(self, names):
        try:
            batch = next(self.dataloader)
            cuda.memcpy_htod(self.device_input, batch.numpy().tobytes())
            return [int(self.device_input)]
        except StopIteration:
            return None

    def read_calibration_cache(self):
        if os.path.exists(self.cache_file):
            with open(self.cache_file, "rb") as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache):
        with open(self.cache_file, "wb") as f:
            f.write(cache)
