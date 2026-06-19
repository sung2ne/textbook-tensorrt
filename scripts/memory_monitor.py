"""추론 실행 중 GPU 메모리를 파이썬에서 추적."""
import subprocess
import threading
import time
import csv
from datetime import datetime

class GPUMemoryMonitor:
    def __init__(self, interval=0.5):
        self.interval = interval
        self.records = []
        self._stop = threading.Event()

    def _sample(self):
        result = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=timestamp,memory.used,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True
        )
        for line in result.stdout.strip().split("\n"):
            ts, used, free = line.split(", ")
            self.records.append({
                "timestamp": ts.strip(),
                "used_mb": int(used),
                "free_mb": int(free),
            })

    def start(self):
        def _loop():
            while not self._stop.is_set():
                self._sample()
                time.sleep(self.interval)
        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join()

    def report(self):
        if not self.records:
            return
        used_vals = [r["used_mb"] for r in self.records]
        print(f"최대 사용 메모리: {max(used_vals)} MiB")
        print(f"평균 사용 메모리: {sum(used_vals)/len(used_vals):.0f} MiB")
        print(f"최소 여유 메모리: {min(r['free_mb'] for r in self.records)} MiB")
