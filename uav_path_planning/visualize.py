"""Plotting utilities for worlds and paths."""
from __future__ import annotations

from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from uav_path_planning.environment import World

Cell = Tuple[int, int]


def plot_world(world: World, start: Cell, goal: Cell, paths: Dict[str, List[Cell]], ax=None):
    """Draw a world with obstacles and any number of named paths."""
    if ax is None:
        ax = plt.gca()
    ax.set_facecolor("white")
    H, W = world.obstacles.shape
    ax.imshow(world.obstacles.astype(np.uint8), cmap="Greys", origin="upper",
              extent=[0, W, H, 0], zorder=0)
    colors = {"A*": "#1f77b4", "RRT*": "#2ca02c", "Diffusion": "#d62728"}
    for name, path in paths.items():
        if not path:
            continue
        pts = np.array(path, dtype=float)
        # center of cells
        pts[:, 0] += 0.5
        pts[:, 1] += 0.5
        ax.plot(pts[:, 1], pts[:, 0], "-o", ms=3, lw=1.8, color=colors.get(name, "#333"),
                label=name, zorder=3)
    ax.plot(start[1] + 0.5, start[0] + 0.5, "s", color="#e66100", ms=9, zorder=4, label="start")
    ax.plot(goal[1] + 0.5, goal[0] + 0.5, "*", color="#0000cc", ms=14, zorder=4, label="goal")
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")


def plot_comparison(world: World, start: Cell, goal: Cell, paths: Dict[str, List[Cell]], out_path: str):
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    plot_world(world, start, goal, paths, ax)
    ax.set_title("Classical planners vs discrete diffusion")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=100)
    plt.close(fig)
