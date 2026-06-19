import tensorrt as trt
import numpy as np

class TRTSession:
    """메모리 누수 방지를 위한 컨텍스트 매니저 래퍼."""

    def __init__(self, engine_path: str):
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            runtime = trt.Runtime(logger)
            self._engine = runtime.deserialize_cuda_engine(f.read())
        self._context = self._engine.create_execution_context()

    
    def __enter__(self):
        return self

    def __exit__(self, *args):
        """명시적 해제: 컨텍스트 관리자로 사용하면 자동 호출."""
        self._context.__del__()
        self._engine.__del__()
        import gc
        gc.collect()

    def infer(self, input_array: np.ndarray) -> np.ndarray:
        self._context.set_input_shape("input", input_array.shape)
        # 출력 버퍼를 매 호출마다 새로 생성하지 않고 재사용
        if not hasattr(self, "_output_buf"):
            out_shape = self._context.get_output_shape("output")
            self._output_buf = np.empty(out_shape, dtype=np.float32)
        self._context.execute_v2([
            input_array.ctypes.data,
            self._output_buf.ctypes.data,
        ])
        return self._output_buf.copy()
    

# 올바른 사용법
with TRTSession("engines/resnet50_fp16.trt") as sess:
    result = sess.infer(np.random.rand(8, 3, 224, 224).astype(np.float32))

# 잘못된 사용법 (누수 발생)
# sess = TRTSession("engines/resnet50_fp16.trt")
# result = sess.infer(data)
# sess가 가비지 컬렉션될 때까지 GPU 메모리 점유
