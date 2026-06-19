import cv2
import cupy as cp
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit  # noqa: F401

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

class YOLOv8TRTPipeline:
    def __init__(self, engine_path: str):
        with open(engine_path, "rb") as f:
            runtime = trt.Runtime(TRT_LOGGER)
            self.engine  = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.stream  = cuda.Stream()
        output_shape = (1, 84, 8400)  # YOLOv8n 출력
        self.d_output = cuda.mem_alloc(int(np.prod(output_shape)) * 4)

    def infer(self, frame_bgr: np.ndarray) -> np.ndarray:
        inp = preprocess_cuda(frame_bgr)  # (1,3,640,640) CuPy
        d_input = inp.data.ptr
        bindings = [d_input, int(self.d_output)]
        self.context.execute_v2(bindings)
        self.stream.synchronize()
        h_out = np.empty((1, 84, 8400), dtype=np.float32)
        cuda.memcpy_dtoh(h_out, self.d_output)
        return h_out

def main():
    pipeline = YOLOv8TRTPipeline("yolov8n_int8.engine")
    cap = cv2.VideoCapture(
        "nvarguscamerasrc ! video/x-raw(memory:NVMM) ! nvvidconv ! "
        "video/x-raw,format=BGRx ! videoconvert ! appsink", cv2.CAP_GSTREAMER
    )
    while True:
        ret, frame = cap.read()
        if not ret: break
        output = pipeline.infer(frame)
        # 후처리(NMS)는 torchvision.ops.nms 또는 cupy 구현 사용
        cv2.imshow("YOLOv8n TRT", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"): break
    cap.release()

if __name__ == "__main__":
    main()
