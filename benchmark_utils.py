import json
import platform
import subprocess

def get_gpu_info() -> dict:
    """측정 환경 메타데이터 수집."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True, check=True
        )
        gpu_name, mem, driver = result.stdout.strip().split(", ")
    except Exception:
        gpu_name, mem, driver = "unknown", "unknown", "unknown"

    return {
        "gpu":            gpu_name,
        "vram":           mem,
        "driver":         driver,
        "cuda_version":   cuda.get_version(),
        "trt_version":    trt.__version__,
        "os":             platform.platform(),
    }

def print_report(stats: dict, env: dict, model: str, batch: int) -> None:
    """신뢰도 높은 벤치마크 보고서 출력."""
    print("=" * 60)
    print(f"모델: {model}  배치: {batch}")
    print(f"GPU : {env['gpu']}  VRAM: {env['vram']}")
    print(f"TRT : {env['trt_version']}  드라이버: {env['driver']}")
    print("-" * 60)
    print(f"평균    : {stats['mean_ms']:.3f} ms")
    print(f"중앙값  : {stats['median_ms']:.3f} ms")
    print(f"p95     : {stats['p95_ms']:.3f} ms")
    print(f"p99     : {stats['p99_ms']:.3f} ms")
    print(f"표준편차: {stats['std_ms']:.3f} ms")
    print(f"처리량  : {stats['throughput_qps']:.1f} QPS")
    print("=" * 60)
