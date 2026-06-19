# 메인 추론 루프: 카메라 → 추론 → 제어

import cv2
import time
import serial
from preprocess_cuda import preprocess_cuda
from trt_infer import TRTInference

# 설정
TARGET_CLASS = 0       # COCO 클래스 0 = person
CONF_THRESHOLD = 0.5
IMAGE_W, IMAGE_H = 640, 640
FRAME_TARGET_FPS = 30

# TRT 엔진 로드
trt_model = TRTInference("yolov8n_int8.engine")

# CSI 카메라 열기 (Jetson nvarguscamerasrc)
GSTREAMER_PIPELINE = (
    "nvarguscamerasrc ! "
    "video/x-raw(memory:NVMM), width=1920, height=1080, framerate=30/1 ! "
    "nvvideoconvert ! "
    "video/x-raw, format=BGRx ! "
    "videoconvert ! "
    "video/x-raw, format=BGR ! appsink"
)
cap = cv2.VideoCapture(GSTREAMER_PIPELINE, cv2.CAP_GSTREAMER)

# UART 모터 컨트롤러 연결
motor = serial.Serial("/dev/ttyUSB0", 9600, timeout=0.1)


frame_count = 0
t0 = time.perf_counter()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    t_start = time.perf_counter()

    # 전처리 (CUDA)
    input_data = preprocess_cuda(frame, 640)

    # 추론
    outputs = trt_model.infer(input_data)

    # 후처리: YOLOv8 출력 파싱 (shape: [1, 84, 8400])
    pred = outputs[0][0].T  # (8400, 84)
    scores = pred[:, 4:].max(axis=1)
    classes = pred[:, 4:].argmax(axis=1)
    mask = (scores > CONF_THRESHOLD) & (classes == TARGET_CLASS)
    detections = pred[mask]

    # 제어: 가장 신뢰도 높은 객체 중심 추적
    if len(detections) > 0:
        best = detections[scores[mask].argmax()]
        cx = best[0] / IMAGE_W  # 정규화 중심 x (0~1)
        error = cx - 0.5        # 중앙에서 편차
        turn_cmd = int(error * 100)  # -50 ~ +50
        motor.write(f"T{turn_cmd:+d}\n".encode())
    else:
        motor.write(b"T+0\n")  # 정지

    t_end = time.perf_counter()
    frame_count += 1

    elapsed_ms = (t_end - t_start) * 1000
    if frame_count % 30 == 0:
        fps = frame_count / (t_end - t0)
        print(f"FPS: {fps:.1f} | 지연: {elapsed_ms:.1f} ms | 검출: {len(detections)}개")


cap.release()
motor.close()
