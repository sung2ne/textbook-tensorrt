# NCCL 토폴로지 로그 파싱 유틸리티

import subprocess
import re
from typing import Dict, List

def get_nccl_topology(world_size: int = 8) -> Dict:
    """
    NCCL_DEBUG=INFO로 토폴로지 정보 추출
    """
    env_vars = {
        "NCCL_DEBUG": "INFO",
        "NCCL_DEBUG_SUBSYS": "GRAPH,INIT",
    }

    # mpirun으로 단순 allreduce를 돌려 로그 수집
    result = subprocess.run(
        ["mpirun", "--np", str(world_size), "python3", "simple_allreduce.py"],
        capture_output=True, text=True,
        env={**__import__("os").environ, **env_vars}
    )

    topology_lines = [
        line for line in result.stderr.splitlines()
        if "Topology" in line or "NVLink" in line or "Channel" in line
    ]

    
    # NVLink 연결 여부 파싱
    has_nvlink = any("NVL" in line for line in topology_lines)
    num_channels = len([l for l in topology_lines if "Channel" in l])

    return {
        "has_nvlink": has_nvlink,
        "num_channels": num_channels,
        "raw_lines": topology_lines,
    }
    
