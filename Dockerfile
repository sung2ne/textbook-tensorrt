# ──────────────────────────────────────────────────
# 스테이지 1: 빌드 이미지 (엔진 변환, 의존성 설치)
# ──────────────────────────────────────────────────
FROM nvcr.io/nvidia/tensorrt:25.03-py3 AS builder

WORKDIR /workspace

# Python 의존성 설치
COPY requirements-build.txt .
RUN pip install --no-cache-dir -r requirements-build.txt

# 모델 변환 스크립트 복사 및 엔진 빌드
COPY scripts/export_engine.py .
COPY models/ models/

# ONNX → TensorRT 엔진 변환
RUN python export_engine.py \
    --model models/resnet50.onnx \
    --output /engines/resnet50_fp16.trt \
    --fp16 \
    --workspace 4096


# ──────────────────────────────────────────────────
# 스테이지 2: 서빙 이미지 (런타임만 포함)
# ──────────────────────────────────────────────────
FROM nvcr.io/nvidia/cuda:12.4.0-cudnn9-runtime-ubuntu22.04 AS runtime

# TensorRT 런타임 라이브러리만 설치 (전체 SDK 불필요)
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3-pip \
    libnvinfer10 libnvinfer-plugin10 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 빌드 스테이지에서 엔진만 복사
COPY --from=builder /engines /app/engines

# 서빙 의존성만 설치
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY src/ src/

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["python", "src/server.py"]
