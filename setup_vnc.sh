# Jetson에 VNC 서버 설치 (헤드리스 운영)

sudo apt-get install -y tigervnc-standalone-server
vncpasswd
vncserver :1 -geometry 1920x1080 -depth 24
# 접속: VNC Viewer로 jetson-robot:5901 연결
