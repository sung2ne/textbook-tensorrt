import queue
import threading
import time
import numpy as np

class DynamicBatchProcessor:
    """
    다수 스트림의 청크를 묶어 TRT 인코더에 배치 처리합니다.
    최대 대기: 50ms (지연과 배치 효율의 균형).
    """
    MAX_BATCH  = 8
    MAX_WAIT_MS = 50

    def __init__(self, encoder_fn):
        self.encoder_fn = encoder_fn
        self.input_q  = queue.Queue()
        self.result_d: dict[int, queue.Queue] = {}
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def submit(self, stream_id: int, mel: np.ndarray) -> np.ndarray:
        result_q: queue.Queue = queue.Queue()
        with self._lock:
            self.result_d[stream_id] = result_q
        self.input_q.put((stream_id, mel))
        return result_q.get(timeout=5.0)

    def _worker(self):
        while True:
            batch_items = []
            try:
                item = self.input_q.get(timeout=0.001)
                batch_items.append(item)
                deadline = time.perf_counter() + self.MAX_WAIT_MS / 1000
                while len(batch_items) < self.MAX_BATCH:
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        break
                    try:
                        batch_items.append(self.input_q.get(timeout=remaining))
                    except queue.Empty:
                        break
            except queue.Empty:
                continue

            if not batch_items:
                continue

            ids  = [x[0] for x in batch_items]
            mels = np.concatenate([x[1] for x in batch_items], axis=0)
            results = self.encoder_fn(mels)  # 배치 추론

            for i, stream_id in enumerate(ids):
                with self._lock:
                    q = self.result_d.pop(stream_id, None)
                if q:
                    q.put(results[i:i+1])
