"""Central hyperparameter configuration.

All tunable defaults live here as dataclasses. Both train.py and eval.py
import these configs; CLI flags override them when explicitly provided.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TrainConfig:
    """Hyperparameters for training the discrete diffusion waypoint generator."""

    # Grid / environment
    height: int = 20
    width: int = 20
    max_len: int = 16          # start + up to (max_len - 2) interior waypoints + goal

    # Data generation
    data_size: int = 4000      # number of procedural training examples
    num_blobs: int = 6         # obstacle blobs per world
    blob_radius: tuple = (2, 4)
    min_start_goal_dist: int = 12
    rrt_fraction: float = 0.4  # share of RRT* (diverse) training examples

    # Model architecture
    d_model: int = 128         # transformer hidden dimension
    n_layers: int = 4          # number of transformer encoder layers
    n_heads: int = 4           # number of attention heads
    dim_feedforward: int = 512 # FFN inner dimension in transformer layers
    dropout: float = 0.1

    # Training loop
    epochs: int = 30
    batch_size: int = 64
    lr: float = 3e-4
    seed: int = 0
    save: str = "runs/model.pt"
    log_every: int = 50


@dataclass
class EvalConfig:
    """Hyperparameters for evaluating the diffusion generator vs classical planners."""

    model: str = "runs/model.pt"
    num_worlds: int = 20       # number of test worlds
    steps: int = 32            # diffusion sampling steps (more = slower, potentially better)
    seed: int = 7
    out: str = "runs/eval"     # output directory for figures and metrics.json


# Convenience presets --------------------------------------------------------

def fast_config() -> TrainConfig:
    """Small/fast config for CPU demos and quick iteration."""
    return TrainConfig(
        epochs=3,
        batch_size=32,
        data_size=500,
        d_model=64,
        n_layers=2,
        n_heads=2,
        save="runs/fast.pt",
    )


def fast_eval_config() -> EvalConfig:
    """Matching eval config for the fast training preset."""
    return EvalConfig(
        model="runs/fast.pt",
        num_worlds=5,
        steps=16,
        out="runs/eval_fast",
    )