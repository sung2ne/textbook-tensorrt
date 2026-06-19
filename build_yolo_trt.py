import tensorrt as trt
import numpy as np
import os

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

class CalibrationDataset(trt.IInt8EntropyCalibrator2):
    """INT8 캘리브레이션 데이터셋. 실제 카메라 이미지 500장 사용."""
    def __init__(self, calib_dir: str, batch_size: int = 8):
        super().__init__()
        import glob, pycuda.driver as cuda
        import pycuda.autoinit  # noqa: F401

        self.files = sorted(glob.glob(os.path.join(calib_dir, "*.jpg")))[:500]
        self.batch_size = batch_size
        self.idx = 0
        self.d_input = cuda.mem_alloc(batch_size * 3 * 640 * 640 * 4)
        self.cache_file = "yolov8n_calib.cache"

    def get_batch_size(self): return self.batch_size

    def get_batch(self, names):
        import cv2, pycuda.driver as cuda
        if self.idx + self.batch_size > len(self.files):
            return None
        batch = []
        for f in self.files[self.idx:self.idx + self.batch_size]:
            img = cv2.resize(cv2.imread(f), (640, 640))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            img = img.transpose(2, 0, 1)  # HWC → CHW
            batch.append(img)
        arr = np.stack(batch).astype(np.float32)
        cuda.memcpy_htod(self.d_input, arr)
        self.idx += self.batch_size
        return [int(self.d_input)]

    def read_calibration_cache(self):
        if os.path.exists(self.cache_file):
            with open(self.cache_file, "rb") as f: return f.read()

    def write_calibration_cache(self, cache):
        with open(self.cache_file, "wb") as f: f.write(cache)


def build_int8_engine(onnx_path: str, engine_path: str,
                       calib_dir: str, workspace_gb: int = 2) -> None:
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network()
    config  = builder.create_builder_config()
    parser  = trt.OnnxParser(network, TRT_LOGGER)

    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(parser.get_error(i))
            raise RuntimeError("ONNX 파싱 실패")

    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE, workspace_gb * 1024 ** 3
    )
    config.set_flag(trt.BuilderFlag.INT8)
    config.set_flag(trt.BuilderFlag.FP16)
    config.int8_calibrator = CalibrationDataset(calib_dir)

    serialized = builder.build_serialized_network(network, config)
    with open(engine_path, "wb") as f:
        f.write(serialized)
    print(f"엔진 저장 완료: {engine_path}")


if __name__ == "__main__":
    build_int8_engine(
        onnx_path="yolov8n.onnx",
        engine_path="yolov8n_int8.engine",
        calib_dir="./calib_images",
    )
