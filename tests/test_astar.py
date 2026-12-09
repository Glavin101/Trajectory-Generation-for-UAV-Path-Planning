"""Tests for planners/astar.py."""
import numpy as np
import pytest

from uav_path_planning.environment import World, _neighbors
from uav_path_planning.planners.astar import astar


@pytest.fixture
def open_world():
    return World(6, 6, np.zeros((6, 6), dtype=bool))


@pytest.fixture
def walled_world():
    """Wall at column 3, gap only at row 0."""
    obstacles = np.zeros((6, 6), dtype=bool)
    obstacles[:, 3] = True
    obstacles[0, 3] = False
    return World(6, 6, obstacles)


@pytest.fixture
def unsolvable_world():
    """Goal completely walled off."""
    obstacles = np.zeros((5, 5), dtype=bool)
    obstacles[:, 2] = True  # full wall at col 2
    return World(5, 5, obstacles)


class TestAstarValidPath:
    def test_start_goal_in_path(self, open_world):
        path = astar(open_world, (0, 0), (5, 5))
        assert path is not None
        assert path[0] == (0, 0)
        assert path[-1] == (5, 5)

    def test_collision_free(self, open_world):
        path = astar(open_world, (0, 0), (5, 5))
        assert open_world.is_free_path(path)

    def test_through_gap(self, walled_world):
        path = astar(walled_world, (3, 0), (3, 4))
        assert path is not None
        assert path[0] == (3, 0)
        assert path[-1] == (3, 4)
        assert walled_world.is_free_path(path)


class TestAstarOptimality:
    def test_straight_line_optimal(self, open_world):
        """On an empty grid, A* should find a diagonal path of cost sqrt(2)*n."""
        path = astar(open_world, (0, 0), (5, 5))
        assert path is not None
        total_cost = sum(
            np.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1])
            for i in range(1, len(path))
        )
        expected = 5 * np.sqrt(2.0)
        assert total_cost == pytest.approx(expected, rel=1e-6)

    def test_known_shortest_path(self):
        """Small grid: verify A* finds the known optimal path."""
        obstacles = np.zeros((3, 3), dtype=bool)
        world = World(3, 3, obstacles)
        path = astar(world, (0, 0), (2, 2))
        assert path is not None
        total_cost = sum(
            np.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1])
            for i in range(1, len(path))
        )
        assert total_cost == pytest.approx(2 * np.sqrt(2.0), rel=1e-6)


class TestAstarUnsolvable:
    def test_returns_none_when_blocked(self, unsolvable_world):
        path = astar(unsolvable_world, (0, 0), (0, 4))
        assert path is None

    def test_start_is_obstacle(self):
        obstacles = np.zeros((3, 3), dtype=bool)
        obstacles[0, 0] = True
        world = World(3, 3, obstacles)
        path = astar(world, (0, 0), (2, 2))
        assert path is None

    def test_goal_is_obstacle(self):
        obstacles = np.zeros((3, 3), dtype=bool)
        obstacles[2, 2] = True
        world = World(3, 3, obstacles)
        path = astar(world, (0, 0), (2, 2))
        assert path is None

    def test_start_equals_goal(self, open_world):
        path = astar(open_world, (2, 2), (2, 2))
        assert path is not None
        assert path == [(2, 2)]