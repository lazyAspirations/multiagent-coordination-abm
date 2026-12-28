"""Grid world and task entities for the multi-agent coordination model."""

from __future__ import annotations

from dataclasses import dataclass
import random


@dataclass
class Task:
    """A service request located on the grid."""

    id: int
    x: int
    y: int
    reward: int
    created_step: int
    deadline: int

    def is_expired(self, step: int) -> bool:
        return step > self.deadline


class GridWorld:
    """Small 4-connected grid with Manhattan geometry.

    Manhattan distance is used both for movement cost and for local sensing /
    communication ranges. Boundaries are closed.
    """

    MOVES = ((1, 0), (-1, 0), (0, 1), (0, -1))

    def __init__(self, width: int, height: int, rng: random.Random) -> None:
        if width < 2 or height < 2:
            raise ValueError("Grid dimensions must be at least 2 x 2")
        self.width = width
        self.height = height
        self.rng = rng

    def random_cell(self) -> tuple[int, int]:
        return self.rng.randrange(self.width), self.rng.randrange(self.height)

    @staticmethod
    def distance(x1: int, y1: int, x2: int, y2: int) -> int:
        return abs(x1 - x2) + abs(y1 - y2)

    def random_neighbor(self, x: int, y: int) -> tuple[int, int]:
        dx, dy = self.rng.choice(self.MOVES)
        nx, ny = x + dx, y + dy
        if 0 <= nx < self.width and 0 <= ny < self.height:
            return nx, ny
        return x, y

    def step_towards(self, x: int, y: int, tx: int, ty: int) -> tuple[int, int]:
        """Take one greedy Manhattan step towards (tx, ty)."""
        dx = tx - x
        dy = ty - y
        if dx == 0 and dy == 0:
            return x, y
        if abs(dx) >= abs(dy) and dx != 0:
            x += 1 if dx > 0 else -1
        elif dy != 0:
            y += 1 if dy > 0 else -1
        return x, y
