# 레이어별 크기 분석
docker history myregistry/trt-server:1.2.0 --human --format \
    "{{.Size}}\t{{.CreatedBy}}" | head -20

# 불필요한 파일 확인 (Dive 도구 활용)
docker run --rm -it \
    -v /var/run/docker.sock:/var/run/docker.sock \
    wagoodman/dive:latest myregistry/trt-server:1.2.0
