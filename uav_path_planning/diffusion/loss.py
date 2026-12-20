"""Masked cross-entropy loss for discrete diffusion training.

Each batch samples t uniformly in [eps, 1], masks interior tokens with
probability t, and trains the model to recover the original tokens. PAD,
start, and goal tokens are never masked. Setting `use_elbo_weight=True`
applies the MDLM 1/t reweighting.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from uav_path_planning.diffusion.schedule import sample_noise_time, elbo_weight


def compute_loss(model, tokens, maps, tokenizer, eps: float = 1e-3, use_elbo_weight: bool = False):
    """tokens: [B, L] int (padded sequences); maps: [B, 1, H, W] float."""
    B, L = tokens.shape
    t = sample_noise_time(B, eps=eps, device=tokens.device)

    mask = (torch.rand_like(tokens.float()) < t[:, None]).bool()
    # never mask pinned start/goal
    mask[:, tokenizer.start_pos] = False
    mask[:, tokenizer.goal_pos] = False
    # PAD tokens are not real waypoints
    is_real = tokens != tokenizer.pad_id
    mask = mask & is_real

    masked_tokens = tokens.clone()
    masked_tokens[mask] = tokenizer.mask_id

    logits = model(masked_tokens, maps, t)  # [B, L, V]
    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tokens.reshape(-1), reduction="none")
    ce = ce.reshape(B, L)

    if use_elbo_weight:
        w = elbo_weight(t, eps)[:, None]  # [B, 1] MDLM 1/t
        loss = (ce * mask.float() * w).sum() / (mask.float() * w).sum().clamp(min=1.0)
    else:
        loss = (ce * mask.float()).sum() / mask.float().sum().clamp(min=1.0)

    # accuracy on masked positions, for logging
    pred = logits.argmax(-1)
    acc = (pred[mask] == tokens[mask]).float().mean().item() if mask.any() else 1.0
    return loss, {"loss": loss.item(), "acc": acc, "t": t.mean().item(), "masked": mask.float().mean().item()}
