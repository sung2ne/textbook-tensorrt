
pip install openai-whisper onnx onnxruntime-gpu

python -c "
import whisper
import torch

model = whisper.load_model('large-v3').cuda().half()
dummy_audio = torch.zeros(1, 80, 3000).cuda().half()  # mel spectrogram

# 인코더 내보내기
torch.onnx.export(
    model.encoder,
    dummy_audio,
    'whisper_encoder.onnx',
    input_names=['mel'],
    output_names=['output'],
    dynamic_axes={'mel': {0: 'batch'}},
    opset_version=17,
)
print('인코더 ONNX 내보내기 완료')
"

# TRT 엔진 빌드 (인코더)
trtexec \
  --onnx=whisper_encoder.onnx \
  --fp16 \
  --saveEngine=whisper_encoder_fp16.engine \
  --minShapes=mel:1x80x3000 \
  --optShapes=mel:4x80x3000 \
  --maxShapes=mel:8x80x3000 \
  --warmUp=5000 \
  --iterations=500
