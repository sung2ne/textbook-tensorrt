# 현재 전력 모드 확인
sudo nvpmodel -q

# 전력 모드 전환
sudo nvpmodel -m 0   # MAXN (최대 성능)
sudo nvpmodel -m 1   # 15W 모드
sudo nvpmodel -m 2   # 10W 모드
sudo nvpmodel -m 3   # 7W 모드 (저전력)

# 전환 후 확인
sudo nvpmodel -q --verbose
