# 온도 모니터링

# CPU/GPU 온도 확인
cat /sys/devices/virtual/thermal/thermal_zone*/temp 2>/dev/null | head -10
# 출력: 52000 (milli-degree, 즉 52°C)

# tegrastats에서 온도 확인
sudo tegrastats --interval 1000 | grep -oP 'tj@\K[0-9.]+'

# 팬 속도 제어 (0~255)
sudo sh -c "echo 200 > /sys/devices/platform/pwm-fan/hwmon/hwmon*/pwm1"

# 팬 자동 제어 복원
sudo sh -c "echo 0 > /sys/devices/platform/pwm-fan/hwmon/hwmon*/pwm1_enable"
