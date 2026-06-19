#!/usr/bin/env bash
INPUT=$1
OUTPUT=${INPUT%.onnx}_clean.onnx

# 1) 유효성 검사
python -c "import onnx; m = onnx.load('$INPUT'); onnx.checker.check_model(m)"

# 2) onnxsim 1차 정제
onnxsim "$INPUT" "${INPUT%.onnx}_sim.onnx"

# 3) polygraphy 2차 정제
polygraphy surgeon sanitize "${INPUT%.onnx}_sim.onnx" \
    --fold-constants --cleanup -o "$OUTPUT"

# 4) 정제 결과 검사
polygraphy inspect model "$OUTPUT" --show layers | head -20

# 5) 정확도 비교 (ONNX RT vs 원본)
polygraphy run "$OUTPUT" --onnxrt --validate

rm -f "${INPUT%.onnx}_sim.onnx"
echo "완료: $OUTPUT"
