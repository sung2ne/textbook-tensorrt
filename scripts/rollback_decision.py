"""자동 롤백 결정 로직."""

ROLLBACK_CONDITIONS = {
    "error_rate_threshold": 0.05,     # 오류율 5% 초과
    "accuracy_diff_threshold": 0.01,  # 정확도 차이 1% 초과
    "latency_regression_ratio": 1.5,  # 레이턴시가 기존 대비 1.5배 이상
    "consecutive_failures": 10,        # 연속 실패 10회
}

def should_rollback(metrics: dict) -> tuple[bool, str]:
    """롤백 여부와 이유 반환."""
    if metrics["error_rate"] > ROLLBACK_CONDITIONS["error_rate_threshold"]:
        return True, f"오류율 {metrics['error_rate']:.1%} > 5%"

    if metrics["accuracy_diff"] > ROLLBACK_CONDITIONS["accuracy_diff_threshold"]:
        return True, f"정확도 차이 {metrics['accuracy_diff']:.3f} > 0.01"

    if metrics["latency_p99"] > metrics["baseline_latency_p99"] * 1.5:
        return True, "P99 레이턴시 기존 대비 1.5배 이상"

    return False, ""
