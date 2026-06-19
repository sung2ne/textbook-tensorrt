# ~/.ssh/config 설정 예시

Host jetson-robot
    HostName 192.168.1.100
    User ubuntu
    IdentityFile ~/.ssh/jetson_key
    ServerAliveInterval 30
    ServerAliveCountMax 3

# 접속
ssh jetson-robot

# 원격 명령 실행
ssh jetson-robot "sudo tegrastats --interval 1000 --stop"

# 포트 포워딩 (Grafana 대시보드를 로컬에서 접근)
ssh -L 3000:localhost:3000 jetson-robot
