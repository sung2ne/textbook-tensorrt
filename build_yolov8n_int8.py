# YOLOv8n INT8 TensorRT 엔진 빌드 (Jetson AGX Orin에서 실행)

import tensorrt as trt
import numpy as np
import os

class ImageCalibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self, calib_data_dir: str, cache_file: str, batch_size: int = 8):
        super().__init__()
        import glob, cv2
        self.batch_size = batch_size
        self.cache_file = cache_file
        self.images = glob.glob(os.path.join(calib_data_dir, "*.jpg"))[:500]
        self.index = 0

        # GPU 버퍼 할당
        import pycuda.driver as cuda
        import pycuda.autoinit
        self.device_input = cuda.mem_alloc(batch_size * 3 * 640 * 640 * 4)

    def get_batch_size(self):
        return self.batch_size

    def get_batch(self, names):
        if self.index + self.batch_size > len(self.images):
            return None
        import cv2, pycuda.driver as cuda
        batch = []
        for img_path in self.images[self.index:self.index + self.batch_size]:
            img = cv2.imread(img_path)
            img = cv2.resize(img, (640, 640))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = img.astype(np.float32) / 255.0
            img = img.transpose(2, 0, 1)  # HWC → CHW
            batch.append(img)
        batch_np = np.stack(batch, axis=0).astype(np.float32)
        cuda.memcpy_htod(self.device_input, batch_np)
        self.index += self.batch_size
        return [int(self.device_input)]

    def read_calibration_cache(self):
        if os.path.exists(self.cache_file):
            with open(self.cache_file, "rb") as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache):
        with open(self.cache_file, "wb") as f:
            f.write(cache)

logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network()
parser = trt.OnnxParser(network, logger)
config = builder.create_builder_config()

config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)

config.set_flag(trt.BuilderFlag.INT8)
config.int8_calibrator = ImageCalibrator(
    calib_data_dir="calib_images/",
    cache_file="yolov8n_calib.cache",
    batch_size=8
)


profile = builder.create_optimization_profile()
profile.set_shape("images", (1, 3, 640, 640), (1, 3, 640, 640), (1, 3, 640, 640))
config.add_optimization_profile(profile)

with open("yolov8n.onnx", "rb") as f:
    if not parser.parse(f.read()):
        for i in range(parser.num_errors):
            print(parser.get_error(i))
        raise RuntimeError("ONNX 파싱 실패")

serialized = builder.build_serialized_network(network, config)
with open("yolov8n_int8.engine", "wb") as f:
    f.write(serialized)

print("INT8 엔진 빌드 완료: yolov8n_int8.engine")
