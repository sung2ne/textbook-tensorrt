# MIPI CSI 카메라를 GPU 메모리로 직접 수신
gst-launch-1.0 nvarguscamerasrc ! \
  video/x-raw(memory:NVMM),width=1920,height=1080,framerate=30/1 ! \
  nvvidconv ! video/x-raw,format=BGRx ! \
  appsink name=sink
