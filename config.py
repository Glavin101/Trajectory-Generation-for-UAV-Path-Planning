"""Baseline hyperparameters for training and evaluation."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TrainConfig:
    """Training defaults."""

    height: int = 20
    width: int = 20
    max_len: int = 16          # start + up to (max_len - 2) interior waypoints + goal

    data_size: int = 4000      # procedural training examples
    num_blobs: int = 6         # obstacle blobs per world
    blob_radius: tuple = (2, 4)
    min_start_goal_dist: int = 12
    rrt_fraction: float = 0.4  # share of RRT* training examples

    d_model: int = 128         # transformer hidden dimension
    n_layers: int = 4          # transformer encoder layers
    n_heads: int = 4           # attention heads
    dim_feedforward: int = 512 # FFN inner dimension
    dropout: float = 0.1

    epochs: int = 30
    batch_size: int = 64
    lr: float = 3e-4
    seed: int = 0
    save: str = "runs/model.pt"
    log_every: int = 50


@dataclass
class EvalConfig:
    """Evaluation defaults."""

    model: str = "runs/model.pt"
    num_worlds: int = 20       # test worlds
    steps: int = 32            # diffusion sampling steps
    seed: int = 7
    out: str = "runs/eval"     # directory for figures and metrics.json