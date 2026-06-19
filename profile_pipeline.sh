# nsys로 CUDA 연산 타임라인 기록

sudo nsys profile \
  --output /tmp/robot_infer \
  --trace cuda,nvtx,osrt \
  --capture-range cudaProfilerApi \
  --duration 10 \
  python3 robot_inference_loop.py

# 결과 분석 (호스트 PC에서 Nsight Systems GUI로 열거나 CLI로 분석)
nsys stats /tmp/robot_infer.nsys-rep
