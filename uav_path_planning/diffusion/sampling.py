"""Token-by-token generation from the masked diffusion model.

Mirrors how masked diffusion language models decode text: start from a fully
masked sequence, then at each discrete sampling step unmask the small set of
positions the model is most confident about, pinning their predicted tokens.
Repeating until nothing is masked yields the waypoint sequence, revealed one
(confidence-ranked) group at a time.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.no_grad()
def sample_waypoints(
    model,
    maps: torch.Tensor,
    start_tokens: torch.Tensor,
    goal_tokens: torch.Tensor,
    tokenizer,
    steps: int,
    device,
) -> torch.Tensor:
    """Generate token sequences conditioned on maps + pinned start/goal.

    maps: [B, 1, H, W]; start_tokens/goal_tokens: [B] int cell ids.
    Returns [B, L] int token arrays.
    """
    B = maps.shape[0]
    L = tokenizer.max_len
    tokens = torch.full((B, L), tokenizer.pad_id, dtype=torch.long, device=device)
    tokens[:, tokenizer.start_pos] = start_tokens
    tokens[:, tokenizer.goal_pos] = goal_tokens
    interior = [i for i in range(L) if i != tokenizer.start_pos and i != tokenizer.goal_pos]
    tokens[:, interior] = tokenizer.mask_id

    still_masked = [set(interior) for _ in range(B)]
    n_avail = len(interior)

    for k in range(1, steps + 1):
        t = 1.0 - (k / steps)  # noise level; 1 -> 0
        logits = model(tokens, maps, torch.full((B,), t, device=device))
        probs = F.softmax(logits, dim=-1)
        conf = probs.max(dim=-1).values  # [B, L]
        # desired number still masked at this noise level
        n_still = round(n_avail * t)
        for b in range(B):
            n_unmask = len(still_masked[b]) - n_still
            if n_unmask <= 0:
                continue
            # rank only still-masked positions by confidence
            pos = torch.tensor(sorted(still_masked[b]), device=device)
            if pos.numel() == 0:
                continue
            c = conf[b, pos]
            top = pos[torch.topk(c, k=min(n_unmask, pos.numel())).indices]
            for p in top.tolist():
                tokens[b, p] = logits[b, p].argmax().item()
                still_masked[b].discard(p)
    return tokens
