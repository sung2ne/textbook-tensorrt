"""AWS Spot 인스턴스 중단 이벤트를 처리하는 핸들러."""
import requests
import threading
import time
import logging
import signal
import sys

logger = logging.getLogger(__name__)

class SpotInterruptionHandler:
    IMDS_URL = "http://169.254.169.254/latest/meta-data/spot/interruption-notice"
    CHECK_INTERVAL = 5   # 5초마다 확인

    def __init__(self, on_interrupt_callback):
        self.callback = on_interrupt_callback
        self._stop = threading.Event()

    
    def start(self):
        """백그라운드에서 Spot 중단 알림을 폴링."""
        def _poll():
            while not self._stop.is_set():
                try:
                    resp = requests.get(
                        self.IMDS_URL,
                        timeout=1,
                        headers={"X-aws-ec2-metadata-token": self._get_token()}
                    )
                    if resp.status_code == 200:
                        logger.warning("Spot 중단 알림 수신. 안전 종료 시작.")
                        self.callback()
                        return
                except requests.exceptions.ConnectionError:
                    pass   # IMDS 접근 불가 = 중단 없음
                self._stop.wait(self.CHECK_INTERVAL)

        self._thread = threading.Thread(target=_poll, daemon=True)
        self._thread.start()
        logger.info("Spot 중단 핸들러 시작.")

    def _get_token(self) -> str:
        """IMDSv2 토큰 취득."""
        resp = requests.put(
            "http://169.254.169.254/latest/api/token",
            headers={"X-aws-ec2-metadata-token-ttl-seconds": "30"},
            timeout=1,
        )
        return resp.text

    def stop(self):
        self._stop.set()
    

def graceful_shutdown():
    """진행 중인 추론 완료 후 서버 종료."""
    logger.info("안전 종료: 신규 요청 거부, 처리 중 요청 완료 대기(최대 90초)")
    # 로드밸런서에서 제거 신호 → 90초 drain → 프로세스 종료
    time.sleep(5)    # 헬스체크 실패 → LB 제거 대기
    time.sleep(85)   # 진행 중 요청 완료 대기
    sys.exit(0)

handler = SpotInterruptionHandler(on_interrupt_callback=graceful_shutdown)
handler.start()
