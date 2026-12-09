"""Training loss: masked-diffusion denoising objective.

For a batch of token sequences we sample t ~ U(eps,1), independently mask each
token with probability t (keeping pinned start/goal and PAD tokens untouched),
and train the model to recover the original tokens at the masked positions.

The objective is masked cross-entropy on masked positions (the stable
MaskGIT / discrete-diffusion objective that underlies MDM text generation).
The MDLM ELBO reweighting (1/t) is available via `use_elbo_weight=True` for a
strictly loss-weighted variant, but the plain form trains more reliably.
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
    # never mask PAD tokens (they are not real tokens)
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
