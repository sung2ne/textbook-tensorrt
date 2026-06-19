# Prometheus Exporter for tegrastats

from prometheus_client import start_http_server, Gauge
import time
from tegrastats_parser import continuous_monitor

# 메트릭 정의
gpu_usage = Gauge("jetson_gpu_usage_percent", "GPU 사용률")
ram_usage = Gauge("jetson_ram_usage_percent", "RAM 사용률")
power_watts = Gauge("jetson_power_watts", "소비 전력 (W)")
temperature = Gauge("jetson_temperature_celsius", "SoC 온도 (°C)")

def main():
    # Prometheus 메트릭 서버 시작 (포트 9100)
    start_http_server(9100)
    print("Jetson Prometheus Exporter 시작: http://localhost:9100/metrics")

    for metrics in continuous_monitor(interval_sec=5.0):
        gpu_usage.set(metrics.get("gpu_pct", 0))
        ram_usage.set(metrics.get("ram_pct", 0))
        power_watts.set(metrics.get("power_mw", 0) / 1000.0)
        temperature.set(metrics.get("temp_c", 0))

if __name__ == "__main__":
    main()
