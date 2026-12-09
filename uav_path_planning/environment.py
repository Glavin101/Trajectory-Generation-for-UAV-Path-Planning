"""Grid-world environment for UAV path planning.

A discrete occupancy grid: each cell is either free or an obstacle. Paths are
sequences of free cells. Waypoints are tokenized as cell ids (row-major) so a
trajectory is literally a sequence of discrete tokens -- the substrate for the
discrete diffusion model.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

Cell = Tuple[int, int]
Path = List[Cell]


@dataclass
class World:
    """A rectangular occupancy grid."""

    height: int
    width: int
    obstacles: np.ndarray  # bool [H, W], True where blocked
    _free_cache: Optional[np.ndarray] = field(default=None, repr=False)

    def in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.height and 0 <= c < self.width

    def is_free(self, r: int, c: int) -> bool:
        return self.in_bounds(r, c) and not self.obstacles[r, c]

    def is_free_path(self, cells: Path) -> bool:
        return all(self.is_free(r, c) for r, c in cells)

    def cells(self) -> np.ndarray:
        """Free cells as [N, 2] array of (row, col), cached per world."""
        if self._free_cache is None:
            self._free_cache = np.argwhere(~self.obstacles)
        return self._free_cache

    def random_free_cell(self, rng: random.Random) -> Cell:
        free = self.cells()
        idx = rng.randrange(len(free))
        return int(free[idx, 0]), int(free[idx, 1])


def bresenham_cells(a: Cell, b: Cell) -> List[Cell]:
    """All cells (inclusive) on the straight line between a and b (Bresenham)."""
    r0, c0 = a
    r1, c1 = b
    dr, dc = abs(r1 - r0), abs(c1 - c0)
    sr = 1 if r0 < r1 else -1
    sc = 1 if c0 < c1 else -1
    err = dc - dr
    cells = []
    r, c = r0, c0
    while True:
        cells.append((r, c))
        if r == r1 and c == c1:
            break
        e2 = 2 * err
        if e2 > -dr:
            err -= dr
            c += sc
        if e2 < dc:
            err += dc
            r += sr
    return cells


def line_of_sight(world: World, a: Cell, b: Cell) -> bool:
    """True if every cell on the segment from a to b is free."""
    return world.is_free_path(bresenham_cells(a, b))


def _neighbors(world: World, r: int, c: int) -> List[Tuple[Cell, float]]:
    """8-connected free neighbors with cost (Manhattan=1, diagonal=sqrt2)."""
    out = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr, nc = r + dr, c + dc
            if not world.is_free(nr, nc):
                continue
            # disallow diagonal cuts through a corner obstacle
            if dr != 0 and dc != 0:
                if world.obstacles[r, nc] or world.obstacles[nr, c]:
                    continue
            cost = 1.0 if (dr == 0 or dc == 0) else np.sqrt(2.0)
            out.append(((nr, nc), cost))
    return out


def generate_world(
    height: int,
    width: int,
    num_blobs: int,
    blob_radius: Tuple[int, int],
    rng: random.Random,
    max_tries: int = 50,
) -> World:
    """Random world with clustered (blobby) obstacles that remains solvable."""
    for _ in range(max_tries):
        obstacles = np.zeros((height, width), dtype=bool)
        for _b in range(num_blobs):
            cr = rng.randrange(height)
            cc = rng.randrange(width)
            radius = rng.randrange(blob_radius[0], blob_radius[1] + 1)
            for dr in range(-radius, radius + 1):
                for dc in range(-radius, radius + 1):
                    if dr * dr + dc * dc <= radius * radius:
                        r, c = cr + dr, cc + dc
                        if 0 <= r < height and 0 <= c < width:
                            obstacles[r, c] = True
        # keep some guaranteed free margin around borders
        obstacles[0, :] = False
        obstacles[-1, :] = False
        obstacles[:, 0] = False
        obstacles[:, -1] = False
        world = World(height, width, obstacles)
        if world.cells().size < 0.4 * height * width:
            continue
        # cheap connectivity sanity check via flood fill
        if _is_connected(world):
            return world
    raise RuntimeError("Could not generate a connected world")


def _is_connected(world: World) -> bool:
    free = world.cells()
    if len(free) == 0:
        return False
    start = (int(free[0, 0]), int(free[0, 1]))
    seen = {start}
    stack = [start]
    while stack:
        r, c = stack.pop()
        for (nr, nc), _cost in _neighbors(world, r, c):
            if (nr, nc) not in seen:
                seen.add((nr, nc))
                stack.append((nr, nc))
    return len(seen) == len(free)


def pick_start_goal(
    world: World, rng: random.Random, min_dist: float
) -> Tuple[Cell, Cell]:
    """Pick a start/goal pair a minimum distance apart."""
    for _ in range(200):
        s = world.random_free_cell(rng)
        g = world.random_free_cell(rng)
        dist = abs(s[0] - g[0]) + abs(s[1] - g[1])
        if dist >= min_dist:
            return s, g
    raise RuntimeError("Could not pick distant start/goal")
