# MIG 활성화 (재부팅 없이)
sudo nvidia-smi -mig 1
sudo nvidia-smi mig -cgi 19,19,19,19,19,19,19 -C  # 7x 1g.10gb 생성

# MIG 인스턴스 확인
nvidia-smi mig -lgip   # 사용 가능한 프로파일
nvidia-smi mig -lgi    # 생성된 인스턴스

# 출력 예:
# +------------------------------------------------------------------------+
# | GPU instances:                                                          |
# | GPU   GI   CI   MIG   Dev   Health   MemP   Bar1P   SM%   Name         |
# |=====+=====+=====+=====+====+========+======+=======+====+=============|
# |   0   0    0    1g    0    OK        10GiB  32GiB   14%  MIG 1g.10gb  |
# |   0   1    0    1g    1    OK        10GiB  32GiB   14%  MIG 1g.10gb  |
# ...
