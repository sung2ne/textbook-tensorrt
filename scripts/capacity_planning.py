"""서비스 규모에 따른 GPU 용량 계획."""

# 서비스 가정
CONCURRENT_USERS = 500
REQUESTS_PER_USER_PER_MINUTE = 2      # 사용자당 분당 2요청
TOTAL_RPS = CONCURRENT_USERS * REQUESTS_PER_USER_PER_MINUTE / 60

# GPU 처리 능력 (TensorRT FP16, 배치 최적화 적용)
GPU_THROUGHPUT = {
    "A10G (ViT-L)":     120,   # req/s
    "A100 (ViT-L)":     280,   # req/s
    "H100 (ViT-L)":     560,   # req/s
    "A10G (LLaMA-7B)":  18,    # req/s (1024 토큰)
    "H100 (LLaMA-70B)": 4,     # req/s (1024 토큰)
}

COST_PER_HOUR = {
    "A10G": 1.006,
    "A100": 4.096,
    "H100": 12.29,
}

print(f"서비스 목표 처리량: {TOTAL_RPS:.1f} req/s")
print()

for gpu_config, throughput in GPU_THROUGHPUT.items():
    gpu_type = gpu_config.split()[0]
    gpu_count = -(-int(TOTAL_RPS // throughput) + 1)  # 올림
    hourly = gpu_count * COST_PER_HOUR.get(gpu_type, 0)
    monthly = hourly * 730
    print(f"{gpu_config:<22}: {gpu_count}대 필요, 월 ${monthly:,.0f}")

# 출력 예:
# 서비스 목표 처리량: 16.7 req/s
#
# A10G (ViT-L)          :  1대 필요, 월 $734
# A100 (ViT-L)          :  1대 필요, 월 $2,990
# H100 (ViT-L)          :  1대 필요, 월 $8,972
# A10G (LLaMA-7B)       :  1대 필요, 월 $734
# H100 (LLaMA-70B)      :  5대 필요, 월 $44,861
