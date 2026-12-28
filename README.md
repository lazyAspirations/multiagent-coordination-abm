# Adaptive Multi-Agent Coordination ABM

A reproducible, pure-Python agent-based model (ABM) of decentralised task
allocation on a grid. It compares four decision regimes — random walk, greedy
local targeting, a three-phase Contract Net Protocol (CNP), and an adaptive
epsilon-greedy bandit — and measures throughput, reward, response time,
deadline misses, fairness, and message overhead.

The project was built to explore two questions central to multi-agent and
complex adaptive systems:

1. When does explicit coordination through communication help a population of
   autonomous agents?
2. What happens when individual agents adapt their own strategy using only
   local task-completion feedback?

## Model at a glance

- **Environment:** a 14 × 14 grid with bounded 4-neighbour movement and
  Manhattan distance. Service tasks appear over time at free cells; each task
  has a reward in `{1, …, 5}` and a deadline (TTL between 35 and 65 steps).
- **Agents:** 8 agents with local vision radius 3 and communication radius 4.
  Agents observe only tasks inside their vision radius and communicate only
  with agents inside their communication radius.
- **Modes**
  - `random`: random walk; tasks are completed only when an agent steps on
    their cell.
  - `greedy`: each idle agent targets its nearest visible task. There is no
    communication and no global task reservation, so agents may duplicate
    effort on the same task.
  - `contract_net`: idle agents run a three-phase Contract Net Protocol:
    1. a manager that sees a task broadcasts a call for proposals;
    2. free agents in communication range bid with their travel distance;
    3. managers offer to the best bidder, and each bidder accepts at most one
       offer per step.
  - `adaptive`: each idle agent chooses between `greedy` and `contract_net`
    with an epsilon-greedy bandit (`epsilon = 0.15`), updating its action
    value with the reward of completed tasks and a small penalty when a
    targeted task is lost or expires.
- **Episode:** 300 steps, 14 initial tasks, maximum 30 active tasks,
  spawn probability 0.30 per step, 20 independent seeds.

## Files

```text
multiagent-coordination-abm/
├── abm/
│   ├── __init__.py
│   ├── agents.py        # Agent state, local sensing, adaptive bandit
│   ├── simulation.py    # Task lifecycle, CNP phases, simulation loop
│   └── world.py         # Grid world and task dataclass
├── tests/
│   └── test_simulation.py
├── run_experiments.py   # Multi-seed benchmark, CSV/JSON exports, plots
├── requirements.txt     # matplotlib (optional, for plots)
└── results/             # Generated outputs included for reproducibility
```

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m unittest discover -s tests -v
python run_experiments.py --seeds 20 --steps 300
```

Outputs are written to `results/`:

- `summary.csv` / `summary.json` — mean and standard deviation per strategy
- `per_seed.csv` — one row per seed and strategy
- `adaptive_history.csv` — average strategy choices over time
- `comparison.png`, `learning_curve.png`

## Observed results

Run with Python 3.13 on a Windows laptop (Intel Core i5-7Y54, 2 cores /
4 logical processors), 20 seeds, 300 steps:

| Mode | Tasks completed | Total reward | Mean response time | Expired | Messages | Jain fairness |
|---|---:|---:|---:|---:|---:|---:|
| Random | 59.55 ± 7.93 | 180.0 ± 31.1 | 17.21 | 32.3 | 0 | 0.861 |
| Greedy | 97.50 ± 10.76 | 297.4 ± 38.7 | 5.14 | 1.6 | 0 | 0.898 |
| Contract Net | **100.20 ± 6.54** | **303.2 ± 21.0** | **5.08** | **1.1** | 692.9 | **0.905** |
| Adaptive bandit | 97.15 ± 10.65 | 297.9 ± 38.9 | 5.17 | 1.5 | 60.9 | 0.894 |

### Interpretation

- Explicit CNP coordination produced the highest mean throughput and reward
  and the lowest variance across seeds, but at a large communication cost
  (about 693 messages per episode vs. 0 for greedy).
- The throughput gain over greedy was modest (about +2.8% completed tasks)
  in this regime; the value of CNP here is also lower variance and slightly
  better fairness/deadline performance.
- The adaptive bandit converged mostly to `greedy`. Because each agent
  receives only its own completion reward, it cannot internalise the shared
  benefit of coordination; with small exploration probability, few agents
  simultaneously choose CNP. This is a useful illustration of the tension
  between individual and collective adaptation in multi-agent systems.
- The model is intentionally small and transparent. Natural extensions are
  congestion-aware rewards, communication costs, heterogeneous agents,
  moving tasks, larger grids, and shared/social learning.

## What this demonstrates

- Agent-based modelling and simulation design (state, environment, update
  order, stochastic seeds, reproducible experiments).
- An implemented distributed coordination protocol (Contract Net) with
  bounded communication on a grid.
- Online adaptive decision-making with an epsilon-greedy bandit and reward
  attribution.
- Multi-seed evaluation with summary statistics, fairness metrics, and
  visualisation.

## Notes for discussion

Be ready to explain: why a task can be completed by only one agent; why the
greedy baseline can duplicate work; how the three CNP phases work; why the
adaptive agents converge to greedy in this setting; and what would change if
the reward included communication or team-level reward.
