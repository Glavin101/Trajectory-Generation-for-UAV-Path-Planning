"""Discrete diffusion noise schedule (MDM / MDLM style).

Forward process: continuous time t in [0,1]. At time t each token is
independently replaced by MASK with probability t (so it is original with
probability 1 - t). t=0 is the clean sequence, t=1 is fully masked.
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
    """MDLM ELBO reweighting: 1 / (1 - \\bar\\alpha_t) with \\bar\\alpha_t = 1 - t.

    This gives weight 1/t, which concentrates learning on the earliest
    denoising steps -- the same weighting used by masked diffusion language
    models (MDLM, Lou et al. 2024).
    """
    return 1.0 / (1.0 - (1.0 - t) + eps)  # == 1/(t + eps)
