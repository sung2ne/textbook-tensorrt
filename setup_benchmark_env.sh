# GPU 클럭 고정 (데이터센터 GPU 전용)
sudo nvidia-smi --lock-gpu-clocks=1410,1410  # A100 최대 클럭
sudo nvidia-smi -pm 1  # 지속 모드 활성화

# 벤치마크 완료 후 해제
# sudo nvidia-smi --reset-gpu-clocks
