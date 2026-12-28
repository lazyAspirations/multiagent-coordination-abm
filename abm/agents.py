"""Agent definitions and local decision rules."""

from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Iterable

from .world import GridWorld, Task

ADAPTIVE_ACTIONS = ("greedy", "contract_net")


@dataclass
class Agent:
    id: int
    x: int
    y: int
    mode: str
    vision: int
    comm_radius: int
    rng: random.Random
    target_id: int | None = None
    current_strategy: str = ""
    last_strategy: str | None = None
    q_values: dict[str, float] = field(
        default_factory=lambda: {action: 0.0 for action in ADAPTIVE_ACTIONS}
    )
    q_visits: dict[str, int] = field(
        default_factory=lambda: {action: 0 for action in ADAPTIVE_ACTIONS}
    )

    def choose_strategy(self, epsilon: float) -> str:
        """Pick a strategy for the current decision step.

        Fixed-strategy agents keep their mode; adaptive agents use an
        epsilon-greedy bandit with optimistic initial values of 0.0.
        """
        if self.mode != "adaptive":
            return self.mode
        if self.rng.random() < epsilon:
            strategy = self.rng.choice(ADAPTIVE_ACTIONS)
        else:
            # Deterministic tie-break: greedy first, then contract_net.
            strategy = max(
                ADAPTIVE_ACTIONS, key=lambda action: (self.q_values[action], -ADAPTIVE_ACTIONS.index(action))
            )
        self.current_strategy = strategy
        return strategy

    def update_q(self, strategy: str, reward: float, alpha: float = 0.25) -> None:
        """Exponential moving-average update for the selected strategy."""
        if self.mode != "adaptive":
            return
        if strategy not in self.q_values:
            return
        self.q_visits[strategy] += 1
        self.q_values[strategy] += alpha * (reward - self.q_values[strategy])

    def visible_tasks(self, tasks: Iterable[Task]) -> list[Task]:
        return [
            task
            for task in tasks
            if GridWorld.distance(self.x, self.y, task.x, task.y) <= self.vision
        ]

    def nearest_task(self, tasks: Iterable[Task]) -> Task | None:
        """Pick the nearest visible task; break ties by reward, then task id."""
        candidates = self.visible_tasks(tasks)
        if not candidates:
            return None
        return min(
            candidates,
            key=lambda t: (
                GridWorld.distance(self.x, self.y, t.x, t.y),
                -t.reward,
                t.id,
            ),
        )
