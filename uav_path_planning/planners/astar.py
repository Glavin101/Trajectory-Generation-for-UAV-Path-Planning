"""A*: optimal grid planner."""
from __future__ import annotations

import time
from typing import List, Optional, Tuple

import numpy as np

from uav_path_planning.environment import World, _neighbors

Cell = Tuple[int, int]
Path = List[Cell]
INF = float("inf")


def astar(world: World, start: Cell, goal: Cell, timeout_s: float = 10.0) -> Optional[Path]:
    """Optimal shortest path on the 8-connected grid. Returns None if unsolvable."""
    if not world.is_free(*start) or not world.is_free(*goal):
        return None
    g_score = {start: 0.0}
    came_from = {}
    open_h: List[Tuple[float, Cell]] = [(0.0, start)]
    closed = set()
    t0 = time.time()
    while open_h:
        if time.time() - t0 > timeout_s:
            return None
        _, current = _pop_heap(open_h)
        if current in closed:
            continue
        closed.add(current)
        if current == goal:
            return _reconstruct(came_from, current)
        for nxt, cost in _neighbors(world, *current):
            if nxt in closed:
                continue
            tentative = g_score[current] + cost
            if tentative < g_score.get(nxt, INF):
                came_from[nxt] = current
                g_score[nxt] = tentative
                _push_heap(open_h, tentative + _heur(nxt, goal), nxt)
    return None


def _heur(a: Cell, b: Cell) -> float:
    dr = abs(a[0] - b[0])
    dc = abs(a[1] - b[1])
    return (dr + dc) + (np.sqrt(2.0) - 2.0) * min(dr, dc)


def _reconstruct(came_from: dict, node: Cell) -> Path:
    path = [node]
    while node in came_from:
        node = came_from[node]
        path.append(node)
    path.reverse()
    return path


def _push_heap(h: list, prio: float, item: Cell) -> None:
    h.append((prio, item))


def _pop_heap(h: list) -> Tuple[float, Cell]:
    idx = 0
    for i in range(1, len(h)):
        if h[i][0] < h[idx][0]:
            idx = i
    return h.pop(idx)
