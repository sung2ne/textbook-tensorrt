# 호스트 PC에서 실행 (macOS/Linux)

# 이미지 다운로드
wget https://developer.nvidia.com/downloads/jetson-orin-nano-jp62-sd-card-image.img.gz

# 압축 해제 및 SD 카드에 쓰기 (macOS 예시)
gunzip jetson-orin-nano-jp62-sd-card-image.img.gz
diskutil list  # SD 카드 장치 확인 (예: /dev/disk4)
diskutil unmountDisk /dev/disk4
sudo dd if=jetson-orin-nano-jp62-sd-card-image.img of=/dev/rdisk4 bs=4m status=progress
