# Speculative Decoding 기본 구현 개념

import torch
from typing import List, Tuple

def speculative_decode_step(
    draft_model,
    target_model,
    context_ids: torch.Tensor,
    draft_k: int = 4,
) -> Tuple[List[int], float]:
    """
    단일 Speculative Decoding 스텝.
    반환: (수락된 토큰 목록, 이번 스텝 수락률)
    """
    # 1. Draft 모델로 K개 초안 생성
    draft_tokens = []
    draft_logits = []
    current_ids = context_ids.clone()

    for _ in range(draft_k):
        with torch.no_grad():
            logit = draft_model(current_ids)[:, -1, :]
        token = torch.argmax(logit, dim=-1)
        draft_tokens.append(token.item())
        draft_logits.append(logit)
        current_ids = torch.cat([current_ids, token.unsqueeze(0)], dim=-1)

    
    # 2. Target 모델이 컨텍스트 + 초안 토큰을 한 번에 검증
    all_ids = torch.cat([context_ids, torch.tensor(draft_tokens).unsqueeze(0)], dim=-1)
    with torch.no_grad():
        target_logits = target_model(all_ids)  # 한 번의 Forward

    # 3. 각 토큰 수락/거부 판단 (거절 샘플링)
    accepted = []
    for i, (draft_tok, d_logit, t_logit) in enumerate(
        zip(draft_tokens, draft_logits, target_logits[0, len(context_ids[0])-1:-1])
    ):
        p_target = torch.softmax(t_logit, dim=-1)[draft_tok]
        p_draft = torch.softmax(d_logit, dim=-1)[draft_tok]
        accept_prob = min(1.0, (p_target / p_draft).item())

        if torch.rand(1).item() < accept_prob:
            accepted.append(draft_tok)
        else:
            # 거부: Target 분포에서 재샘플링하고 종료
            adjusted = torch.clamp(torch.softmax(t_logit, dim=-1) - torch.softmax(d_logit, dim=-1), min=0)
            accepted.append(torch.multinomial(adjusted / adjusted.sum(), 1).item())
            break
    

    acceptance_rate = len(accepted) / draft_k
    return accepted, acceptance_rate
