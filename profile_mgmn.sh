# NCCL 통신 병목 프로파일링

# NCCL 상세 로그 활성화
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=ALL
export NCCL_PROTO=Simple  # Simple / LL / LL128 중 선택

# Nsight Systems로 전체 타임라인 캡처

mpirun --np 8 --hostfile hosts.txt \
  nsys profile \
    --trace=cuda,nccl,nvtx \
    --output=./profile/rank%q{OMPI_COMM_WORLD_RANK} \
  python3 run_inference.py


# 결과 분석: ncu 리포트에서 AllReduce/Send/Recv 커널 시간 확인
nsys stats ./profile/rank0.nsys-rep --report gputrace
