# nccl-tests로 공식 성능 측정

# nccl-tests 빌드
git clone https://github.com/NVIDIA/nccl-tests.git
cd nccl-tests && make MPI=1 MPI_HOME=/usr/local/mpi CUDA_HOME=/usr/local/cuda


# 8-GPU AllReduce 성능 측정
./build/all_reduce_perf \
  -b 1M \
  -e 1G \
  -f 2 \
  -g 8 \
  -w 20 \
  -n 100 \
  -c 1  # 결과 검증 활성화


# 출력 예시 (H100 NVLink):
# Size(B)   Algo BW(GB/s)
# 1048576   Ring  142.5
# 268435456 Tree  558.3
# 1073741824 Tree  580.1
