# 커널별 실행 시간 합계 (상위 20개)
nsys stats \
    --report cuda_gpu_kern_sum \
    /tmp/trt_profile.nsys-rep \
    | head -25

# CUDA 메모리 복사 통계
nsys stats \
    --report cuda_gpu_mem_size_sum \
    /tmp/trt_profile.nsys-rep

# 출력 예:
# Time(%)  Total Time (ns)  Instances  Avg (ns)  Name
# -------  ---------------  ---------  --------  ----
#  45.2%     234,521,432        800    293,152   conv2d_fp16_...
#  18.7%      97,012,314        800    121,265   gemm_fp16_...
#   8.1%      42,018,222        100    420,182   [CUDA memcpy HtoD]
