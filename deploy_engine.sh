# 호스트 PC에서 실행: 새 엔진 파일을 Jetson에 배포

#!/bin/bash
JETSON_HOST="jetson-robot"
ENGINE_FILE="${1:-yolov8n_int8.engine}"
REMOTE_PATH="/opt/robot/models/"

echo "[배포] 엔진 파일 전송 중..."
rsync -avz --progress "$ENGINE_FILE" "${JETSON_HOST}:${REMOTE_PATH}"

echo "[배포] 추론 서비스 재시작..."
ssh "$JETSON_HOST" "sudo systemctl restart robot-inference.service"

echo "[배포] 서비스 상태 확인..."
ssh "$JETSON_HOST" "sudo systemctl status robot-inference.service --no-pager"
