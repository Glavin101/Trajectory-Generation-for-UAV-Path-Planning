"""Tests for environment.py: world generation, is_free/in_bounds, bresenham, line_of_sight."""
import random

import numpy as np
import pytest

from uav_path_planning.environment import (
    World,
    bresenham_cells,
    generate_world,
    line_of_sight,
    pick_start_goal,
    _is_connected,
    _neighbors,
)


@pytest.fixture
def empty_world():
    obstacles = np.zeros((5, 5), dtype=bool)
    return World(5, 5, obstacles)


@pytest.fixture
def walled_world():
    """A world with a wall of obstacles down column 2 (except row 0)."""
    obstacles = np.zeros((5, 5), dtype=bool)
    obstacles[:, 2] = True
    obstacles[0, 2] = False  # gap at top
    return World(5, 5, obstacles)


class TestInBounds:
    def test_inside(self, empty_world):
        assert empty_world.in_bounds(0, 0)
        assert empty_world.in_bounds(4, 4)

    def test_outside(self, empty_world):
        assert not empty_world.in_bounds(-1, 0)
        assert not empty_world.in_bounds(0, 5)
        assert not empty_world.in_bounds(5, 3)
        assert not empty_world.in_bounds(0, -1)


class TestIsFree:
    def test_free_cell(self, empty_world):
        assert empty_world.is_free(2, 2)

    def test_obstacle_cell(self, walled_world):
        assert not walled_world.is_free(3, 2)

    def test_out_of_bounds_not_free(self, empty_world):
        assert not empty_world.is_free(-1, 0)
        assert not empty_world.is_free(0, 5)


class TestFreePath:
    def test_all_free(self, empty_world):
        assert empty_world.is_free_path([(0, 0), (2, 3), (4, 4)])

    def test_one_blocked(self, walled_world):
        assert not walled_world.is_free_path([(0, 0), (3, 2), (4, 4)])


class TestBresenham:
    def test_same_cell(self):
        cells = bresenham_cells((2, 3), (2, 3))
        assert cells == [(2, 3)]

    def test_straight_line_horizontal(self):
        cells = bresenham_cells((0, 0), (0, 4))
        assert cells[0] == (0, 0)
        assert cells[-1] == (0, 4)
        for r, c in cells:
            assert r == 0

    def test_straight_line_vertical(self):
        cells = bresenham_cells((0, 0), (3, 0))
        assert cells[0] == (0, 0)
        assert cells[-1] == (3, 0)
        for r, c in cells:
            assert c == 0

    def test_diagonal(self):
        cells = bresenham_cells((0, 0), (3, 3))
        assert cells[0] == (0, 0)
        assert cells[-1] == (3, 3)
        for r, c in cells:
            assert r == c

    def test_endpoints_included(self):
        cells = bresenham_cells((1, 2), (4, 6))
        assert cells[0] == (1, 2)
        assert cells[-1] == (4, 6)


class TestLineOfSight:
    def test_clear_path(self, empty_world):
        assert line_of_sight(empty_world, (0, 0), (4, 4))

    def test_blocked_by_wall(self, walled_world):
        assert not line_of_sight(walled_world, (3, 0), (3, 4))

    def test_through_gap(self, walled_world):
        assert line_of_sight(walled_world, (0, 0), (0, 4))


class TestNeighbors:
    def test_corner_cutting_blocked(self):
        """Diagonal move through a corner obstacle should be disallowed."""
        obstacles = np.zeros((3, 3), dtype=bool)
        obstacles[0, 1] = True  # block (0,1)
        world = World(3, 3, obstacles)
        nbrs = _neighbors(world, 1, 0)
        neighbor_cells = [c for c, _ in nbrs]
        assert (0, 1) not in neighbor_cells

    def test_diagonal_cost(self):
        world = World(3, 3, np.zeros((3, 3), dtype=bool))
        nbrs = _neighbors(world, 1, 1)
        for cell, cost in nbrs:
            dr = abs(cell[0] - 1)
            dc = abs(cell[1] - 1)
            if dr == 0 or dc == 0:
                assert cost == pytest.approx(1.0)
            else:
                assert cost == pytest.approx(np.sqrt(2.0))


class TestGenerateWorld:
    def test_produces_connected_world(self):
        rng = random.Random(42)
        world = generate_world(10, 10, 3, (1, 2), rng)
        assert world.height == 10
        assert world.width == 10
        assert _is_connected(world)

    def test_border_is_free(self):
        rng = random.Random(7)
        world = generate_world(8, 8, 4, (1, 3), rng)
        for c in range(8):
            assert world.is_free(0, c)
            assert world.is_free(7, c)
        for r in range(8):
            assert world.is_free(r, 0)
            assert world.is_free(r, 7)

    def test_all_generated_are_connected(self):
        rng = random.Random(123)
        for _ in range(5):
            world = generate_world(12, 12, 3, (1, 2), rng)
            assert _is_connected(world)

    def test_free_cells_at_least_40_percent(self):
        rng = random.Random(0)
        world = generate_world(10, 10, 6, (2, 4), rng)
        assert len(world.cells()) >= 0.4 * 10 * 10


class TestPickStartGoal:
    def test_distance_met(self):
        rng = random.Random(99)
        world = generate_world(10, 10, 2, (1, 2), rng)
        s, g = pick_start_goal(world, rng, min_dist=5)
        dist = abs(s[0] - g[0]) + abs(s[1] - g[1])
        assert dist >= 5

    def test_both_free(self):
        rng = random.Random(55)
        world = generate_world(10, 10, 2, (1, 2), rng)
        s, g = pick_start_goal(world, rng, min_dist=3)
        assert world.is_free(*s)
        assert world.is_free(*g)