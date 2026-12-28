"""Simulation engine for the multi-agent coordination ABM."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any

from .agents import ADAPTIVE_ACTIONS, Agent
from .world import GridWorld, Task


@dataclass
class SimulationConfig:
    width: int = 14
    height: int = 14
    n_agents: int = 8
    steps: int = 300
    initial_tasks: int = 14
    max_tasks: int = 30
    spawn_prob: float = 0.30
    ttl_min: int = 35
    ttl_max: int = 65
    vision: int = 3
    comm_radius: int = 4
    mode: str = "adaptive"  # random | greedy | contract_net | adaptive
    epsilon: float = 0.15
    alpha: float = 0.25
    seed: int = 0

    def validate(self) -> None:
        if self.mode not in {"random", "greedy", "contract_net", "adaptive"}:
            raise ValueError(f"Unknown mode: {self.mode}")
        if self.n_agents < 1:
            raise ValueError("n_agents must be >= 1")
        if self.max_tasks < self.initial_tasks:
            raise ValueError("max_tasks must be >= initial_tasks")
        if self.ttl_min > self.ttl_max:
            raise ValueError("ttl_min must be <= ttl_max")


class Simulation:
    """One episode of decentralized task allocation on a grid.

    Modes
    -----
    random
        Agents perform a random walk and complete tasks only when they land on
        their cell (opportunistic baseline).
    greedy
        Each idle agent targets its nearest locally visible task. There is no
        inter-agent communication, so two agents may target the same task.
    contract_net
        Idle agents run a three-phase Contract Net Protocol over a limited
        communication radius: call for proposals -> bids -> awards. Each
        bidder accepts at most one award per step.
    adaptive
        Same environment, but every idle agent selects between ``greedy`` and
        ``contract_net`` using an epsilon-greedy bandit updated from task
        completion rewards (and small penalties for lost/expired targets).
    """

    def __init__(self, config: SimulationConfig) -> None:
        config.validate()
        self.config = config
        self.rng = random.Random(config.seed)
        self.world = GridWorld(config.width, config.height, self.rng)
        self.tasks: dict[int, Task] = {}
        self.completed_tasks = 0
        self.expired_tasks = 0
        self.total_reward = 0
        self.total_response_time = 0
        self.messages = 0
        self.messages_by_kind = {"call": 0, "bid": 0, "offer": 0}
        self.agent_completions = [0] * config.n_agents
        self.agent_rewards = [0] * config.n_agents
        self.strategy_selections = {s: 0 for s in ("random", "greedy", "contract_net")}
        self.adaptive_q_means: list[tuple[float, float]] = []
        self.step_history: list[dict[str, float]] = []
        self._next_task_id = 0

        self.agents: list[Agent] = []
        for i in range(config.n_agents):
            x, y = self.world.random_cell()
            self.agents.append(
                Agent(
                    id=i,
                    x=x,
                    y=y,
                    mode=config.mode,
                    vision=config.vision,
                    comm_radius=config.comm_radius,
                    rng=random.Random(self.rng.randrange(1 << 30)),
                )
            )

        for _ in range(config.initial_tasks):
            self._spawn_task(step=0, force=True)

    # ------------------------------------------------------------------ tasks
    def _alive_tasks(self) -> list[Task]:
        return list(self.tasks.values())

    def _spawn_task(self, step: int, force: bool = False) -> None:
        if len(self.tasks) >= self.config.max_tasks:
            return
        if not force and self.rng.random() >= self.config.spawn_prob:
            return
        occupied = {(task.x, task.y) for task in self.tasks.values()}
        free_cells = [
            (x, y)
            for x in range(self.config.width)
            for y in range(self.config.height)
            if (x, y) not in occupied
        ]
        if not free_cells:
            return
        x, y = self.rng.choice(free_cells)
        task = Task(
            id=self._next_task_id,
            x=x,
            y=y,
            reward=self.rng.randint(1, 5),
            created_step=step,
            deadline=step + self.rng.randint(self.config.ttl_min, self.config.ttl_max),
        )
        self._next_task_id += 1
        self.tasks[task.id] = task

    def _expire_tasks(self, step: int) -> None:
        expired_ids = [tid for tid, task in self.tasks.items() if task.is_expired(step)]
        for tid in expired_ids:
            del self.tasks[tid]
            self.expired_tasks += 1
            for agent in self.agents:
                if agent.target_id == tid:
                    if agent.mode == "adaptive" and agent.last_strategy in agent.q_values:
                        agent.update_q(agent.last_strategy, -0.2, self.config.alpha)
                    agent.target_id = None

    def _complete_task(self, task: Task, agent: Agent, step: int) -> None:
        if task.id not in self.tasks:
            return
        del self.tasks[task.id]
        self.completed_tasks += 1
        self.total_reward += task.reward
        self.total_response_time += max(0, step - task.created_step)
        self.agent_completions[agent.id] += 1
        self.agent_rewards[agent.id] += task.reward
        if agent.mode == "adaptive" and agent.last_strategy in agent.q_values:
            agent.update_q(agent.last_strategy, float(task.reward), self.config.alpha)
        if agent.target_id == task.id:
            agent.target_id = None

    def _task_at(self, x: int, y: int) -> Task | None:
        for task in self.tasks.values():
            if task.x == x and task.y == y:
                return task
        return None

    # --------------------------------------------------------------- decisions
    def _choose_local_targets(self) -> None:
        alive = self._alive_tasks()
        for agent in self.agents:
            if agent.target_id is not None:
                if agent.target_id not in self.tasks:
                    agent.target_id = None
                else:
                    continue
            strategy = agent.choose_strategy(self.config.epsilon)
            agent.last_strategy = strategy
            self.strategy_selections[strategy] += 1
            if strategy == "greedy":
                task = agent.nearest_task(alive)
                if task is not None:
                    agent.target_id = task.id
            # random and contract_net agents are handled by their own phases

    def _run_contract_net(self) -> None:
        """Three-phase CNP among idle agents whose current strategy is CNP."""
        participants = [
            a
            for a in self.agents
            if a.target_id is None and a.last_strategy == "contract_net"
        ]
        if not participants:
            return

        alive = self._alive_tasks()
        by_id = {a.id: a for a in self.agents}

        # Phase 1: an idle agent that senses a task calls for proposals.
        managers: list[tuple[Agent, Task]] = []
        for manager in participants:
            task = manager.nearest_task(alive)
            if task is not None:
                managers.append((manager, task))

        calls: list[tuple[Agent, Task, list[Agent]]] = []
        for manager, task in managers:
            receivers = [
                a
                for a in participants
                if self.world.distance(manager.x, manager.y, a.x, a.y)
                <= manager.comm_radius
            ]
            if receivers:
                calls.append((manager, task, receivers))
                self._count_message("call", len(receivers))

        if not calls:
            return

        # Phase 2: every free agent that hears a call sends a bid (distance).
        bids: dict[int, list[tuple[int, int, int]]] = {manager.id: [] for manager, _, _ in calls}
        for manager, task, receivers in calls:
            for bidder in receivers:
                cost = self.world.distance(bidder.x, bidder.y, task.x, task.y)
                bids[manager.id].append((cost, bidder.id, task.id))
                self._count_message("bid", 1)

        # Phase 3: managers offer to the best bidder; bidders accept <= 1 offer.
        best_offer: dict[int, tuple[int, int]] = {}  # bidder_id -> (cost, task_id)
        offers: list[tuple[int, int, int]] = []  # (bidder_id, task_id, cost)
        for manager, task, _ in calls:
            if not bids[manager.id]:
                continue
            cost, bidder_id, task_id = min(bids[manager.id], key=lambda b: (b[0], b[1]))
            offers.append((bidder_id, task_id, cost))
            self._count_message("offer", 1)
        for bidder_id, task_id, cost in offers:
            current = best_offer.get(bidder_id)
            if current is None or (cost, task_id) < current:
                best_offer[bidder_id] = (cost, task_id)
        for bidder_id, (_, task_id) in best_offer.items():
            if task_id in self.tasks:
                by_id[bidder_id].target_id = task_id

    def _count_message(self, kind: str, count: int = 1) -> None:
        self.messages += count
        self.messages_by_kind[kind] += count

    # -------------------------------------------------------------------- move
    def _move_agents(self, step: int) -> None:
        for agent in self.agents:
            task = self.tasks.get(agent.target_id) if agent.target_id is not None else None
            if task is not None:
                if agent.x == task.x and agent.y == task.y:
                    self._complete_task(task, agent, step)
                else:
                    agent.x, agent.y = self.world.step_towards(agent.x, agent.y, task.x, task.y)
                    task = self.tasks.get(agent.target_id)
                    if task is not None and agent.x == task.x and agent.y == task.y:
                        self._complete_task(task, agent, step)
            else:
                agent.target_id = None
                agent.x, agent.y = self.world.random_neighbor(agent.x, agent.y)
                task = self._task_at(agent.x, agent.y)
                if task is not None:
                    self._complete_task(task, agent, step)

    # --------------------------------------------------------------------- run
    def step(self, step: int) -> None:
        self._spawn_task(step)
        self._expire_tasks(step)
        self._choose_local_targets()
        self._run_contract_net()
        self._move_agents(step)

        cnp_count = sum(1 for a in self.agents if a.last_strategy == "contract_net")
        greedy_count = sum(1 for a in self.agents if a.last_strategy == "greedy")
        self.step_history.append(
            {
                "step": step,
                "completed": self.completed_tasks,
                "expired": self.expired_tasks,
                "reward": self.total_reward,
                "messages": self.messages,
                "contract_net_agents": cnp_count,
                "greedy_agents": greedy_count,
            }
        )

    def run(self) -> dict[str, Any]:
        for step in range(self.config.steps):
            self.step(step)
        return self.summary()

    def summary(self) -> dict[str, Any]:
        n = self.config.n_agents
        mean_response = (
            self.total_response_time / self.completed_tasks
            if self.completed_tasks
            else 0.0
        )
        if self.completed_tasks:
            counts = self.agent_completions
            jain = (sum(counts) ** 2) / (n * sum(c * c for c in counts))
        else:
            jain = 0.0
        q_means = {
            action: sum(a.q_values[action] for a in self.agents) / n
            for action in ADAPTIVE_ACTIONS
        }
        return {
            "mode": self.config.mode,
            "seed": self.config.seed,
            "completed": self.completed_tasks,
            "expired": self.expired_tasks,
            "total_reward": self.total_reward,
            "mean_response_time": mean_response,
            "messages": self.messages,
            "messages_call": self.messages_by_kind["call"],
            "messages_bid": self.messages_by_kind["bid"],
            "messages_offer": self.messages_by_kind["offer"],
            "fairness_jain": jain,
            "greedy_selections": self.strategy_selections.get("greedy", 0),
            "contract_net_selections": self.strategy_selections.get("contract_net", 0),
            "random_selections": self.strategy_selections.get("random", 0),
            "q_greedy": q_means["greedy"],
            "q_contract_net": q_means["contract_net"],
            "per_agent_completions": list(self.agent_completions),
            "step_history": self.step_history,
        }
