"""RRT*: sampling-based grid planner (near-optimal, diverse)."""
from __future__ import annotations

import random
import time
from typing import List, Optional, Tuple

import numpy as np

from uav_path_planning.environment import World, line_of_sight

Cell = Tuple[int, int]
Path = List[Cell]
INF = float("inf")


def rrt_star(
    world: World,
    start: Cell,
    goal: Cell,
    max_nodes: int = 4000,
    goal_sample_prob: float = 0.1,
    connect_radius: int = 4,
    seed: Optional[int] = None,
    timeout_s: float = 10.0,
) -> Optional[Path]:
    """Sampling-based planner on the grid using line-of-sight edges.

    Nodes are free cells; an edge exists when the straight segment between two
    cells is fully free (Bresenham). RRT* rewires to keep the tree near-optimal
    while remaining diverse.
    """
    if not world.is_free(*start) or not world.is_free(*goal):
        return None
    if start == goal:
        return [start]
    rng = random.Random(seed)
    nodes: List[Cell] = [start]
    parent: dict[Cell, Cell] = {}
    cost: dict[Cell, float] = {start: 0.0}
    goal_node: Optional[Cell] = None
    t0 = time.time()

    for _ in range(max_nodes):
        if time.time() - t0 > timeout_s:
            break
        if rng.random() < goal_sample_prob:
            sample = goal
        else:
            sample = world.random_free_cell(rng)
        nearest = _nearest(nodes, sample)
        if not line_of_sight(world, nearest, sample):
            continue
        new = sample
        if new in nodes:
            continue
        neighbors = _radius_neighbors(world, nodes, new, connect_radius)
        best_parent = None
        best_cost = INF
        for nb in neighbors:
            cand = cost[nb] + _dist(nb, new)
            if cand < best_cost:
                best_cost = cand
                best_parent = nb
        if best_parent is None:
            continue
        nodes.append(new)
        parent[new] = best_parent
        cost[new] = best_cost
        for nb in neighbors:
            if nb is best_parent:
                continue
            cand = cost[new] + _dist(new, nb)
            if cand < cost[nb]:
                parent[nb] = new
                cost[nb] = cand
        if new == goal:
            goal_node = new

    if goal_node is None:
        nearest = _nearest(nodes, goal)
        if line_of_sight(world, nearest, goal):
            if nearest != goal:
                nodes.append(goal)
                parent[goal] = nearest
                cost[goal] = cost[nearest] + _dist(nearest, goal)
            goal_node = goal
        else:
            return None
    return _reconstruct(parent, goal_node)


def _dist(a: Cell, b: Cell) -> float:
    return np.hypot(a[0] - b[0], a[1] - b[1])


def _nearest(nodes: List[Cell], q: Cell) -> Cell:
    best = nodes[0]
    bd = INF
    for n in nodes:
        d = _dist(n, q)
        if d < bd:
            bd = d
            best = n
    return best


def _radius_neighbors(world: World, nodes: List[Cell], q: Cell, radius: int) -> List[Cell]:
    out = []
    for n in nodes:
        if n == q:
            continue
        if _dist(n, q) <= radius and line_of_sight(world, n, q):
            out.append(n)
    return out


def _reconstruct(came_from: dict, node: Cell) -> Path:
    path = [node]
    while node in came_from:
        node = came_from[node]
        path.append(node)
    path.reverse()
    return path
