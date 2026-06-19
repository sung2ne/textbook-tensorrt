import time
import torch
import numpy as np
from transformers import WhisperProcessor, WhisperForConditionalGeneration

def measure_whisper_rtf(model_id: str, audio_np: np.ndarray,
                         sample_rate: int = 16000, n_runs: int = 20) -> dict:
    """PyTorch FP16 Whisper RTF 측정."""
    processor = WhisperProcessor.from_pretrained(model_id)
    model = WhisperForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.float16
    ).to("cuda").eval()

    audio_len_sec = len(audio_np) / sample_rate
    inputs = processor(audio_np, return_tensors="pt",
                       sampling_rate=sample_rate).input_features.cuda().half()

    # 워밍업
    with torch.no_grad():
        for _ in range(5):
            model.generate(inputs, max_new_tokens=448, num_beams=5)
    torch.cuda.synchronize()

    # 측정
    times = []
    with torch.no_grad():
        for _ in range(n_runs):
            t0 = time.perf_counter()
            model.generate(inputs, max_new_tokens=448, num_beams=5)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)

    mean_sec = float(np.mean(times))
    return {
        "audio_len_sec": audio_len_sec,
        "mean_inference_sec": mean_sec,
        "rtf": mean_sec / audio_len_sec,
    }
