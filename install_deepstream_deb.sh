# JetPack 6.x에서 DeepStream 7.x DEB 설치

# 사전 의존성
sudo apt-get install -y \
  libssl3 libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
  libgstrtspserver-1.0-0 libjansson4

# DeepStream DEB 설치 (NVIDIA 개발자 다운로드)
sudo dpkg -i deepstream-7.1_7.1.0-1_arm64.deb
sudo ldconfig
deepstream-app --version
