"""Bidirectional transformer denoiser for discrete waypoint diffusion.

The model observes a (partially masked) sequence of waypoint tokens plus the
obstacle map and the timestep t, and predicts logits over the vocabulary for
every position -- i.e. it learns p(x_i | x_masked, map, start, goal, t).

Conditioning is injected three ways:
  * per-token obstacle feature at the cell each real token occupies (local),
  * a global obstacle-map embedding added to every token (context),
  * a timestep embedding added to every token (noise level).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _pos_emb(seq_len: int, d_model: int) -> torch.Tensor:
    pe = torch.zeros(seq_len, d_model)
    pos = torch.arange(seq_len).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class _ObstacleEncoder(nn.Module):
    """Small CNN compressing the binary map into a [H, W, d] feature map."""

    def __init__(self, height: int, width: int, d_model: int):
        super().__init__()
        self.height = height
        self.width = width
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.Conv2d(128, d_model, 1),
        )
        self.global_proj = nn.Linear(d_model, d_model)
        self.mask_feature = nn.Parameter(torch.zeros(d_model))

    def forward(self, maps: torch.Tensor, token_rc: torch.Tensor, is_real: torch.Tensor):
        # maps: [B, 1, H, W]; token_rc: [B, L, 2] (r,c) per position; is_real: [B, L]
        feats = self.net(maps)  # [B, d, H, W]
        B, _, H, W = feats.shape
        feats = feats.permute(0, 2, 3, 1)  # [B, H, W, d]
        r = token_rc[..., 0].clamp(0, H - 1)
        c = token_rc[..., 1].clamp(0, W - 1)
        per_cell = feats[
            torch.arange(B, device=feats.device)[:, None],
            r,
            c,
        ]  # [B, L, d]
        # masked/padded positions get a learned placeholder feature
        ph = self.mask_feature[None, None, :].expand(B, per_cell.shape[1], -1)
        per_cell = torch.where(is_real.unsqueeze(-1).bool(), per_cell, ph)
        # global context embedding
        global_feat = feats.mean(dim=(1, 2))  # [B, d]
        global_feat = torch.tanh(self.global_proj(global_feat))
        return per_cell, global_feat


class WaypointMDM(nn.Module):
    def __init__(
        self,
        height: int,
        width: int,
        max_len: int,
        vocab_size: int,
        mask_id: int,
        pad_id: int,
        d_model: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.height = height
        self.width = width
        self.max_len = max_len
        self.mask_id = mask_id
        self.pad_id = pad_id
        self.d_model = d_model

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.obstacle_enc = _ObstacleEncoder(height, width, d_model)
        self.time_mlp = nn.Sequential(
            nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model)
        )
        self.register_buffer("pos_emb", _pos_emb(max_len, d_model))
        # rc coordinates for every token id (cell ids); mask/pad -> (0,0) unused
        rc = torch.stack(torch.unravel_index(torch.arange(vocab_size - 2), (height, width)), dim=1)
        rc = torch.cat([rc, torch.zeros(2, 2, dtype=rc.dtype)], dim=0)
        self.register_buffer("tok_rc", rc)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, tokens: torch.Tensor, maps: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """tokens: [B, L] int; maps: [B, 1, H, W] float; t: [B] float in [0,1]."""
        B, L = tokens.shape
        x = self.tok_emb(tokens)  # [B, L, d]

        # per-token rc from token id; real cells only
        token_rc = self.tok_rc[tokens]  # [B, L, 2]
        is_real = (tokens != self.mask_id) & (tokens != self.pad_id)
        cell_feat, global_feat = self.obstacle_enc(maps, token_rc, is_real)

        x = x + cell_feat
        x = x + self.pos_emb[:L][None]
        # timestep + global-map conditioning added to every token
        t_feat = self._time_embed(t)  # [B, d]
        x = x + t_feat[:, None, :] + global_feat[:, None, :]

        x = self.transformer(x)
        return self.head(x)

    def _time_embed(self, t: torch.Tensor) -> torch.Tensor:
        B = t.shape[0]
        half = self.d_model // 2
        emb = torch.zeros(B, half, device=t.device)
        freqs = torch.arange(half, device=t.device).float()
        freqs = 1.0 / (10000 ** (freqs / half))
        emb = t[:, None] * freqs[None]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)  # [B, d]
        return self.time_mlp(emb)
