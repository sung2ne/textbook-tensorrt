# NCCL 토폴로지 탐색 결과 확인


NCCL_DEBUG=INFO \
NCCL_DEBUG_SUBSYS=GRAPH \
python3 -c "
import torch
import torch.distributed as dist

dist.init_process_group(backend='nccl')
tensor = torch.randn(1024, device='cuda')
dist.all_reduce(tensor)
print('AllReduce 완료')
dist.destroy_process_group()
" 2>&1 | grep -E "(Topology|Channel|Ring|Tree|NVLink|PCIe|IB)"
