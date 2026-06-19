import tensorrt as trt
import numpy as np
import torch

runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
with open("model.engine", "rb") as f:
    engine = runtime.deserialize_cuda_engine(f.read())
context = engine.create_execution_context()

# 런타임에 입력 형상 결정 (예: batch=16)
input_shape = (16, 3, 224, 224)
context.set_input_shape("input", input_shape)

# 출력 형상 자동 계산
output_shape = context.get_tensor_shape("output")
print(f"입력: {input_shape}, 출력: {tuple(output_shape)}")

# 입출력 텐서 할당
x = torch.randn(input_shape).cuda()
y = torch.empty(tuple(output_shape)).cuda()
context.set_tensor_address("input", x.data_ptr())
context.set_tensor_address("output", y.data_ptr())

# 추론
stream = torch.cuda.current_stream()
context.execute_async_v3(stream.cuda_stream)
stream.synchronize()
