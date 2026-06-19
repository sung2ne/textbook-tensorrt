import tritonclient.http as httpclient
import tritonclient.utils.shared_memory as shm
import numpy as np

client = httpclient.InferenceServerClient("localhost:8000")

# 시스템 공유 메모리 블록 등록
shm_handle = shm.create_shared_memory_region(
    "input_shm", "/dev/shm/input_shm", 3 * 224 * 224 * 4
)
client.register_system_shared_memory("input_shm", "/dev/shm/input_shm",
                                        3 * 224 * 224 * 4)

# 공유 메모리에 데이터 쓰기
img = np.random.randn(1, 3, 224, 224).astype(np.float32)
shm.set_shared_memory_region(shm_handle, [img])

inputs = [httpclient.InferInput("input", [1, 3, 224, 224], "FP32")]
inputs[0].set_shared_memory("input_shm", 3 * 224 * 224 * 4)

result = client.infer("resnet50", inputs)
