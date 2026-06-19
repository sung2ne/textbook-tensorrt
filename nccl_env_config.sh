# NCCL 통신 경로 수동 제어

# NVLink 사용 비활성화 (디버그/테스트 목적)
export NCCL_P2P_DISABLE=1   # P2P(NVLink) 비활성화
export NCCL_SHM_DISABLE=1   # Shared Memory 비활성화

# Infiniband 설정
export NCCL_IB_HCA="mlx5_0,mlx5_1"  # 사용할 IB HCA 명세
export NCCL_IB_GID_INDEX=3           # RoCE GID 인덱스
export NCCL_IB_TIMEOUT=22            # IB 타임아웃 (2^22 = 4.2초)
export NCCL_IB_RETRY_CNT=7           # IB 재시도 횟수

# 네트워크 인터페이스 선택
export NCCL_SOCKET_IFNAME="eth0"     # 소켓 기반 통신 인터페이스

# 크로스 노드 최적화
export NCCL_NET_GDR_LEVEL=5         # GPU Direct RDMA 레벨 (0~5)
export NCCL_BUFFSIZE=8388608        # 버퍼 크기 (8MB, 기본 4MB)
