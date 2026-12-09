"""Training data: random worlds solved by the classical planners.

Each example is a (world, start, goal) tuple with a reference trajectory
produced by A* (optimal) or RRT* (diverse). The discrete diffusion model learns
to imitate/regress these waypoint sequences conditioned on the map + endpoints.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, replace
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from uav_path_planning.environment import World, generate_world, pick_start_goal
from uav_path_planning.planners import astar, rrt_star
from uav_path_planning.tokenizer import Tokenizer

Cell = Tuple[int, int]


@dataclass
class Config:
    height: int = 20
    width: int = 20
    max_len: int = 16  # start + up to 14 interior waypoints + goal
    num_blobs: int = 6
    blob_radius: tuple = (2, 4)
    min_start_goal_dist: int = 12
    rrt_fraction: float = 0.4  # share of RRT* (diverse) examples
    rrt_max_nodes: int = 3000
    seed: int = 0


def _solve(world: World, start: Cell, goal: Cell, cfg: Config, rng: random.Random):
    use_rrt = rng.random() < cfg.rrt_fraction
    if use_rrt:
        path = rrt_star(
            world, start, goal,
            max_nodes=cfg.rrt_max_nodes, connect_radius=6, seed=rng.randrange(2**31),
        )
    else:
        path = astar(world, start, goal)
    return path


def build_examples(cfg: Config, count: int) -> List[tuple]:
    """Generate `count` (map, start, goal, tokens) examples."""
    rng = random.Random(cfg.seed)
    tok = Tokenizer(cfg.height, cfg.width, cfg.max_len)
    examples = []
    attempts = 0
    while len(examples) < count and attempts < count * 20:
        attempts += 1
        world = generate_world(
            cfg.height, cfg.width, cfg.num_blobs, cfg.blob_radius, rng
        )
        try:
            start, goal = pick_start_goal(world, rng, cfg.min_start_goal_dist)
        except RuntimeError:
            continue
        path = _solve(world, start, goal, cfg, rng)
        if path is None or len(path) < 3:
            continue
        tokens = tok.encode(path)
        # keep only examples short enough to fit the token budget meaningfully
        if (tokens != tok.pad_id).sum() > cfg.max_len:
            continue
        examples.append((world.obstacles.astype(np.float32), start, goal, tokens))
    return examples


class PathDataset(Dataset):
    def __init__(self, cfg: Config, count: int):
        self.cfg = cfg
        self.tok = Tokenizer(cfg.height, cfg.width, cfg.max_len)
        # scale planner budget to the grid so small configs stay fast
        if count <= 1000 and cfg.rrt_max_nodes == 3000:
            cfg = replace(
                cfg,
                rrt_max_nodes=600,
                num_blobs=max(2, cfg.num_blobs // 2),
                min_start_goal_dist=min(cfg.min_start_goal_dist, (cfg.height + cfg.width) // 2),
            )
        self.examples = build_examples(cfg, count)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        obstacles, start, goal, tokens = self.examples[i]
        return {
            "map": torch.from_numpy(obstacles)[None],  # [1, H, W]
            "tokens": torch.from_numpy(tokens).long(),
            "start": torch.tensor(self.tok._cell_id(start), dtype=torch.long),
            "goal": torch.tensor(self.tok._cell_id(goal), dtype=torch.long),
        }
