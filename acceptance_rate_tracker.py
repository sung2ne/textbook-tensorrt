# Speculative Decoding 승인률 측정 및 처리량 계산
from dataclasses import dataclass, field
from typing import List
import time

@dataclass
class SpecDecStats:
    total_draft_tokens: int = 0
    total_accepted_tokens: int = 0
    total_target_forward_passes: int = 0
    total_output_tokens: int = 0
    start_time: float = field(default_factory=time.perf_counter)

    @property
    def acceptance_rate(self) -> float:
        if self.total_draft_tokens == 0:
            return 0.0
        return self.total_accepted_tokens / self.total_draft_tokens

    @property
    def avg_tokens_per_step(self) -> float:
        """평균적으로 Target 한 번 Forward에 몇 개 토큰 생성"""
        if self.total_target_forward_passes == 0:
            return 0.0
        return self.total_output_tokens / self.total_target_forward_passes

    @property
    def throughput_tokens_per_sec(self) -> float:
        elapsed = time.perf_counter() - self.start_time
        return self.total_output_tokens / elapsed

    def report(self):
        print(f"승인률: {self.acceptance_rate:.2%}")
        print(f"스텝당 평균 토큰: {self.avg_tokens_per_step:.2f}")
        print(f"처리량: {self.throughput_tokens_per_sec:.1f} tokens/sec")

        # 이론적 처리량 향상 배율
        # α = 0.7, K = 4이면 약 2.4개/스텝 → 단순 AR 대비 2.4배
        theoretical_speedup = (1 - self.acceptance_rate ** 4) / (1 - self.acceptance_rate) / 1
        print(f"이론적 처리량 향상: {theoretical_speedup:.2f}×")
