# 새 버전 컨테이너 OTA 업데이트 스크립트

#!/bin/bash
set -e

NEW_IMAGE="registry.example.com/robot-inference:${1:-latest}"
COMPOSE_FILE="/opt/robot/docker-compose.yml"

echo "[OTA] 새 이미지 Pull: $NEW_IMAGE"
docker pull "$NEW_IMAGE"

echo "[OTA] 서비스 재시작"
docker compose -f "$COMPOSE_FILE" up -d --no-deps inference

echo "[OTA] 헬스체크"
sleep 5
if docker compose -f "$COMPOSE_FILE" ps | grep -q "running"; then
    echo "[OTA] 업데이트 성공"
else
    echo "[OTA] 업데이트 실패 — 롤백"
    docker compose -f "$COMPOSE_FILE" up -d --no-deps \
        --scale inference=1 inference
    exit 1
fi
