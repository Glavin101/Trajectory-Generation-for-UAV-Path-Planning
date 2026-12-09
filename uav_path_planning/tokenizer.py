"""Discrete tokenization of waypoints.

A trajectory is a fixed-length sequence of *tokens*. Each real grid cell is a
token; plus a MASK token (used by the discrete diffusion process) and a PAD
token (for variable-length trajectories). Start and goal are pinned at the
first and last sequence positions and are always given as conditioning.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

Cell = Tuple[int, int]


class Tokenizer:
    def __init__(self, height: int, width: int, max_len: int):
        self.height = height
        self.width = width
        self.max_len = max_len  # includes start + goal slots
        self.num_cells = height * width
        self.mask_id = self.num_cells
        self.pad_id = self.num_cells + 1
        self.vocab_size = self.num_cells + 2
        self.start_pos = 0
        self.goal_pos = max_len - 1
        self.num_interior = max_len - 2
        # cache cell -> (r, c) for obstacle-feature gathering
        self.cell_to_rc = np.stack(
            np.unravel_index(np.arange(self.num_cells), (height, width)), axis=1
        )

    def encode(self, path: List[Cell]) -> np.ndarray:
        """Map a path of free cells to a token array [max_len] (PAD-padded)."""
        tokens = np.full(self.max_len, self.pad_id, dtype=np.int64)
        tokens[self.start_pos] = self._cell_id(path[0])
        tokens[self.goal_pos] = self._cell_id(path[-1])
        interior = [self._cell_id(c) for c in path[1:-1]]
        interior = interior[: self.num_interior]
        tokens[self.start_pos + 1 : self.start_pos + 1 + len(interior)] = interior
        return tokens

    def decode(self, tokens: np.ndarray) -> List[Cell]:
        """Recover the path (as cells) from a token array, dropping PAD/MASK."""
        cells = []
        for t in tokens:
            if t == self.pad_id or t == self.mask_id:
                continue
            cells.append(tuple(self.cell_to_rc[int(t)]))
        return cells

    def _cell_id(self, cell: Cell) -> int:
        return int(cell[0]) * self.width + int(cell[1])
