#!/bin/bash

# 2초 간격으로 GPU 메모리·활용률·온도 출력
nvidia-smi dmon \
    --select=u,m,t,p \
    --delay=2 \
    --id=0

# 출력 예:
# # gpu   pwr  gtemp  mtemp    sm   mem   enc   dec   jpg   ofa   fb  bar1
# #        W      C      C     %     %     %     %     %     %  MiB   MiB
#     0   180     62      -    78    45     0     0     0     0 8192  2048

# GPU 메모리만 모니터링
watch -n 1 "nvidia-smi --query-gpu=memory.used,memory.free,memory.total \
    --format=csv,noheader,nounits"
