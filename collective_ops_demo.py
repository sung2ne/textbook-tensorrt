# AllReduce, AllGather, ReduceScatter 실제 사용 예시
import tensorrt_llm
from tensorrt_llm import functional as F

def tp_attention_layer(q, k, v, o_weight, tp_size):
    """
    Multi-Head Attention에서 TP 구현:
    - QKV projection: column-parallel (AllGather 불필요)
    - O projection: row-parallel (AllReduce 필요)
    """
    # QKV는 각 GPU가 자신의 헤드만 계산 (column-parallel)
    # attention_output: [batch, seq, d_model/tp_size]
    attention_output = compute_attention(q, k, v)

    # O projection (row-parallel)
    partial_out = F.matmul(attention_output, o_weight)

    
    # AllReduce로 전체 GPU의 partial_out 합산
    full_out = F.allreduce(
        tensor=partial_out,
        group=list(range(tp_size)),
        strategy=tensorrt_llm.AllReduceStrategy.RING,
    )
    

    return full_out

def sequence_parallel_ffn(x, w1, w2, tp_size):
    """
    Sequence Parallelism: 시퀀스 차원도 GPU에 분산
    ReduceScatter → 연산 → AllGather 패턴
    """
    
    # 1. ReduceScatter: 시퀀스를 GPU에 분산
    x_sharded = F.reducescatter(x, group=list(range(tp_size)))

    # 2. 각 GPU가 자신의 시퀀스 조각에서 FFN 연산
    h = F.matmul(x_sharded, w1)
    h = F.gelu(h)
    out_sharded = F.matmul(h, w2)

    # 3. AllGather: 시퀀스 조각을 다시 모음
    out = F.allgather(out_sharded, group=list(range(tp_size)))
    

    return out
