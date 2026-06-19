import torch
import numpy as np


class SileroVADChunker:
    """Silero VAD로 발화 구간만 추출합니다."""
    THRESHOLD = 0.5
    SAMPLE_RATE = 16000
    WINDOW_SIZE = 512  # 32ms

    def __init__(self):
        self.model, _ = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            onnx=True,
        )
        self.model.eval()

    def is_speech(self, chunk: np.ndarray) -> bool:
        """chunk: (512,) float32 @ 16kHz"""
        tensor = torch.from_numpy(chunk).unsqueeze(0)
        with torch.no_grad():
            prob = self.model(tensor, self.SAMPLE_RATE).item()
        return prob > self.THRESHOLD

    def extract_speech_segments(
        self, audio: np.ndarray, min_speech_ms: int = 300
    ) -> list[tuple[int, int]]:
        """발화 구간 (start_sample, end_sample) 목록 반환."""
        segments = []
        in_speech = False
        seg_start = 0
        for i in range(0, len(audio) - self.WINDOW_SIZE, self.WINDOW_SIZE):
            chunk = audio[i:i + self.WINDOW_SIZE]
            if self.is_speech(chunk):
                if not in_speech:
                    seg_start = i
                    in_speech = True
            else:
                if in_speech:
                    duration_ms = (i - seg_start) / self.SAMPLE_RATE * 1000
                    if duration_ms >= min_speech_ms:
                        segments.append((seg_start, i))
                    in_speech = False
        return segments
