# Jetson에 Tailscale 설치

curl -fsSL https://tailscale.com/install.sh | sh
sudo tailscale up --authkey=<auth-key>

# 이후 어디서든 접속 가능
ssh ubuntu@jetson-robot.tailnet-name.ts.net
