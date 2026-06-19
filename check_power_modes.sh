# Orin Nano에서 사용 가능한 전력 모드 확인
sudo nvpmodel -q --verbose
cat /etc/nvpmodel.conf | grep -A5 "POWER_MODEL"
