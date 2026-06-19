
import tensorrt as trt
import numpy as np
import pycuda.driver as cuda

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

def load_trt_engine(engine_path: str):
    with open(engine_path, "rb") as f:
        runtime = trt.Runtime(TRT_LOGGER)
        return runtime.deserialize_cuda_engine(f.read())

def run_trt_bert(engine_path: str, input_ids: np.ndarray,
                 attention_mask: np.ndarray, token_type_ids: np.ndarray):
    engine  = load_trt_engine(engine_path)
    context = engine.create_execution_context()

    h_inputs = [input_ids, attention_mask, token_type_ids]
    d_inputs = [cuda.mem_alloc(x.nbytes) for x in h_inputs]
    output_shape = (input_ids.shape[0], input_ids.shape[1], 768)
    d_output = cuda.mem_alloc(int(np.prod(output_shape)) * 4)

    stream = cuda.Stream()
    for h, d in zip(h_inputs, d_inputs):
        cuda.memcpy_htod_async(d, h, stream)

    bindings = [int(d) for d in d_inputs] + [int(d_output)]
    context.execute_v2(bindings)
    stream.synchronize()

    h_output = np.empty(output_shape, dtype=np.float32)
    cuda.memcpy_dtoh(h_output, d_output)
    return h_output
