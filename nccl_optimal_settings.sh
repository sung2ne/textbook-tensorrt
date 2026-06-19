# H100 NVLink 8-GPU 최적 NCCL 설정


# 토폴로지 인식
export NCCL_DEBUG=WARN           # 운영: WARN, 디버그: INFO
export NCCL_DEBUG_SUBSYS=GRAPH   # 토폴로지 정보만 출력

# 알고리즘 선택
export NCCL_TREE_THRESHOLD=4194304  # 4MB 이상 → Tree
export NCCL_PROTO=LL128             # NVLink 최적 프로토콜

# NVLink 설정
export NCCL_P2P_LEVEL=NVL          # NVLink 우선 사용 강제
export NCCL_NET_GDR_LEVEL=5        # GPU Direct RDMA 최대화

# 버퍼 및 채널
export NCCL_BUFFSIZE=8388608    # 8MB 버퍼 (기본 4MB)
export NCCL_MIN_NCHANNELS=4     # 최소 채널 수
export NCCL_MAX_NCHANNELS=32    # 최대 채널 수
