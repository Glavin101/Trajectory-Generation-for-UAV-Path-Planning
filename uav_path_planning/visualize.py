"""Plotting utilities for worlds and paths."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from uav_path_planning.environment import World

Cell = Tuple[int, int]

COLORS = {"A*": "#1f77b4", "RRT*": "#2ca02c", "Diffusion": "#d62728"}


def plot_world(
    world: World,
    start: Cell,
    goal: Cell,
    paths: Dict[str, Optional[List[Cell]]],
    ax=None,
):
    """Draw a world with obstacles and any number of named paths.

    Each value in *paths* may be None (planner failed), an empty list, or a
    list of cells.  Valid paths are drawn as solid lines; None/empty paths get
    a dashed annotation so the viewer can see which methods succeeded.
    """
    if ax is None:
        ax = plt.gca()
    ax.set_facecolor("white")
    H, W = world.obstacles.shape
    ax.imshow(
        world.obstacles.astype(np.uint8),
        cmap="Greys",
        origin="upper",
        extent=[0, W, H, 0],
        zorder=0,
    )

    handles: Dict[str, object] = {}

    for name, path in paths.items():
        color = COLORS.get(name, "#333")
        if path is None or len(path) < 2:
            label = f"{name} (failed)"
            ax.plot([], [], "--", color=color, lw=1.5, alpha=0.5, label=label, zorder=2)
            continue

        pts = np.array(path, dtype=float)
        pts[:, 0] += 0.5
        pts[:, 1] += 0.5
        line, = ax.plot(
            pts[:, 1], pts[:, 0], "-o", ms=3, lw=1.8, color=color, label=name, zorder=3
        )
        handles[name] = line

    start_h = ax.plot(
        start[1] + 0.5, start[0] + 0.5, "s", color="#e66100", ms=9, zorder=4, label="start"
    )[0]
    goal_h = ax.plot(
        goal[1] + 0.5, goal[0] + 0.5, "*", color="#0000cc", ms=14, zorder=4, label="goal"
    )[0]

    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    return handles


def plot_comparison(
    world: World,
    start: Cell,
    goal: Cell,
    paths: Dict[str, Optional[List[Cell]]],
    out_path: str,
):
    """Save a side-by-side comparison figure."""
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    plot_world(world, start, goal, paths, ax)
    ax.set_title("Classical planners vs discrete diffusion")
    handles = [h for h in ax.get_legend_handles_labels()]
    if handles[0]:
        ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=100)
    plt.close(fig)


def plot_single(
    world: World,
    start: Cell,
    goal: Cell,
    path: Optional[List[Cell]],
    method_name: str,
    out_path: str,
):
    """Save a figure for a single planner result."""
    fig, ax = plt.subplots(figsize=(5.0, 5.0))
    name_key = "A*" if method_name == "astar" else ("RRT*" if method_name == "rrt" else "Diffusion")
    paths: Dict[str, Optional[List[Cell]]] = {name_key: path}
    plot_world(world, start, goal, paths, ax)
    ax.set_title(f"{name_key} path")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=100)
    plt.close(fig)