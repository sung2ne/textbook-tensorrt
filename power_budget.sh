# 현재 전력 소비를 INA3221 센서로 직접 읽기 (AGX Orin DevKit)

# INA3221 sysfs 경로 (모델에 따라 다를 수 있음)
cat /sys/bus/i2c/drivers/ina3221x/1-0040/iio:device0/in_power0_input
# 출력: 15250 (mW 단위)
