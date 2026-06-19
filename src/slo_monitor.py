import time
from prometheus_client import Histogram, Counter

TTFT_HISTOGRAM = Histogram(
    "llm_time_to_first_token_seconds",
    "첫 토큰 수신까지 소요 시간",
    buckets=[0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
)

TPOT_HISTOGRAM = Histogram(
    "llm_time_per_output_token_seconds",
    "출력 토큰당 평균 생성 시간",
    buckets=[0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
)

SLO_VIOLATION_COUNTER = Counter(
    "llm_slo_violation_total",
    "SLO 위반 횟수",
    ["violation_type"]
)

class StreamingInferenceMonitor:
    TTFT_SLO = 1.0     # 1초 이내 첫 토큰
    TPOT_SLO = 0.05    # 50ms 이내 토큰 생성

    def __init__(self):
        self.request_start = None
        self.first_token_time = None
        self.token_times = []

    def on_request_start(self):
        self.request_start = time.perf_counter()

    def on_first_token(self):
        self.first_token_time = time.perf_counter()
        ttft = self.first_token_time - self.request_start
        TTFT_HISTOGRAM.observe(ttft)
        if ttft > self.TTFT_SLO:
            SLO_VIOLATION_COUNTER.labels(violation_type="ttft").inc()

    def on_token(self):
        now = time.perf_counter()
        if self.token_times:
            tpot = now - self.token_times[-1]
            TPOT_HISTOGRAM.observe(tpot)
            if tpot > self.TPOT_SLO:
                SLO_VIOLATION_COUNTER.labels(violation_type="tpot").inc()
        self.token_times.append(now)
