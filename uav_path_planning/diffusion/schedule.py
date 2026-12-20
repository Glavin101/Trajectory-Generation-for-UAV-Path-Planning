"""Masking schedule for discrete diffusion.

At noise time t in [0, 1], each token is replaced by MASK with probability t.
t = 0 leaves the sequence clean; t = 1 masks every token.
"""
from __future__ import annotations

import torch


def sample_noise_time(batch: int, eps: float = 1e-3, device=None) -> torch.Tensor:
    """Sample a training timestep uniformly in [eps, 1]."""
    t = torch.rand(batch, device=device) * (1.0 - eps) + eps
    return t


def mask_prob(t: torch.Tensor) -> torch.Tensor:
    """Probability a token is masked at time t."""
    return t


def elbo_weight(t: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """MDLM ELBO weight 1 / (1 - \\bar\\alpha_t), where \\bar\\alpha_t = 1 - t.

    With eps added to t, this is 1 / (t + eps). Lou et al., 2024.
    """
    return 1.0 / (t + eps)
