# throttling 이벤트 로그 확인
dmesg | grep -i "throttl\|thermal" | tail -20

# CPU 최대 클럭과 현재 클럭 비교
for cpu in /sys/devices/system/cpu/cpu[0-9]*/cpufreq; do
    max=$(cat $cpu/cpuinfo_max_freq 2>/dev/null)
    cur=$(cat $cpu/scaling_cur_freq 2>/dev/null)
    echo "max=$max cur=$cur ratio=$(echo "scale=2; $cur/$max" | bc)"
done
