import tensorrt as trt
import numpy as np
import cuda.bindings.runtime as cudart

logger = trt.Logger(trt.Logger.WARNING)
with open("engines/resnet50_fp16.trt", "rb") as f:
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(f.read())

context = engine.create_execution_context()
context.set_input_shape("input", (8, 3, 224, 224))

import ctypes
# NVTX 마커로 프로파일링 구간 표시
nvtx = ctypes.cdll.LoadLibrary("libnvToolsExt.so")


for i in range(100):
    dummy = np.random.rand(8, 3, 224, 224).astype(np.float32)

    # NVTX 범위 시작: Nsight에서 구간으로 표시됨
    nvtx.nvtxRangePushA(f"inference_iter_{i}".encode())

    cudart.cudaProfilerStart()
    context.execute_v2([dummy.ctypes.data])
    cudart.cudaProfilerStop()

    nvtx.nvtxRangePop()


print("프로파일링 완료. /tmp/trt_profile.nsys-rep 확인")
