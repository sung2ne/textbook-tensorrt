import numpy as np
import torch
from collections import deque

class StreamingSTT:
    """
    VAD(Voice Activity Detection) 기반 청크 분리 스트리밍 STT.
    청크 단위: 5초 (VAD로 발화 경계 감지 후 조정).
    """
    SAMPLE_RATE = 16000
    CHUNK_SEC   = 5       # 기본 청크 길이
    OVERLAP_SEC = 0.5     # 이전 청크와 겹침 (문맥 유지)

    def __init__(self, encoder_engine_path: str, decoder_model):
        import tensorrt as trt, pycuda.driver as cuda
        TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        with open(encoder_engine_path, "rb") as f:
            runtime = trt.Runtime(TRT_LOGGER)
            self.engine  = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.decoder = decoder_model  # PyTorch 디코더 (또는 TRT-LLM)
        self.buffer  = deque()
        self._import_cuda = cuda

    def add_audio(self, samples: np.ndarray) -> None:
        """16kHz, float32 샘플을 버퍼에 추가합니다."""
        self.buffer.extend(samples.tolist())

    def process_chunk(self) -> str | None:
        chunk_samples = self.CHUNK_SEC * self.SAMPLE_RATE
        if len(self.buffer) < chunk_samples:
            return None
        chunk = np.array([self.buffer.popleft() for _ in range(chunk_samples)],
                         dtype=np.float32)
        mel = self._audio_to_mel(chunk)
        encoder_out = self._run_encoder(mel)
        return self._run_decoder(encoder_out)

    def _audio_to_mel(self, audio: np.ndarray) -> np.ndarray:
        import whisper
        return whisper.log_mel_spectrogram(audio).numpy()[np.newaxis]

    def _run_encoder(self, mel: np.ndarray) -> np.ndarray:
        import pycuda.driver as cuda
        d_mel    = cuda.mem_alloc(mel.nbytes)
        d_output = cuda.mem_alloc(1500 * 1280 * 4)  # (1500, hidden=1280)
        cuda.memcpy_htod(d_mel, mel)
        self.context.execute_v2([int(d_mel), int(d_output)])
        h_out = np.empty((1, 1500, 1280), dtype=np.float32)
        cuda.memcpy_dtoh(h_out, d_output)
        return h_out
