"""Run multi-seed experiments for the adaptive multi-agent coordination ABM.

Usage:
    python run_experiments.py
    python run_experiments.py --seeds 30 --steps 300 --no-plots
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

from abm import Simulation, SimulationConfig

MODES = ("random", "greedy", "contract_net", "adaptive")


def run_suite(
    modes: tuple[str, ...] = MODES,
    seeds: int = 20,
    steps: int = 300,
    outdir: Path | None = None,
) -> tuple[list[dict], dict]:
    outdir = outdir or Path("results")
    outdir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    histories: dict[str, list[list[dict]]] = {mode: [] for mode in modes}

    for mode in modes:
        for seed in range(seeds):
            cfg = SimulationConfig(mode=mode, seed=seed, steps=steps)
            sim = Simulation(cfg)
            result = sim.run()
            histories[mode].append(result.pop("step_history"))
            rows.append(result)

    with (outdir / "per_seed.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: v for k, v in row.items() if k != "per_agent_completions"})

    summary_rows = []
    for mode in modes:
        subset = [r for r in rows if r["mode"] == mode]
        summary = {"mode": mode}
        for metric in (
            "completed",
            "expired",
            "total_reward",
            "mean_response_time",
            "messages",
            "fairness_jain",
        ):
            values = [float(r[metric]) for r in subset]
            summary[f"{metric}_mean"] = statistics.mean(values)
            summary[f"{metric}_sd"] = statistics.stdev(values) if len(values) > 1 else 0.0
        summary_rows.append(summary)

    with (outdir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # Save a compact history for the learning-curve plot (adaptive only).
    adaptive_hist = histories.get("adaptive", [])
    if adaptive_hist:
        averaged = []
        for step_idx in range(len(adaptive_hist[0])):
            cnp_share = statistics.mean(
                h[step_idx]["contract_net_agents"] for h in adaptive_hist
            )
            greedy_share = statistics.mean(
                h[step_idx]["greedy_agents"] for h in adaptive_hist
            )
            completed = statistics.mean(h[step_idx]["completed"] for h in adaptive_hist)
            averaged.append(
                {
                    "step": step_idx,
                    "mean_cnp_agents": cnp_share,
                    "mean_greedy_agents": greedy_share,
                    "mean_cumulative_completed": completed,
                }
            )
        with (outdir / "adaptive_history.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(averaged[0].keys()))
            writer.writeheader()
            writer.writerows(averaged)

    with (outdir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary_rows, f, indent=2)

    return rows, {"summary": summary_rows, "histories": histories}


def plot_results(summary_rows: list[dict], histories: dict, outdir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        print(f"[warn] matplotlib unavailable, skipping plots: {exc}")
        return

    modes = [r["mode"] for r in summary_rows]
    labels = ["Random", "Greedy", "Contract Net", "Adaptive"]
    colors = ["#8c96a6", "#4c78a8", "#f58518", "#2f9e44"]

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    metrics = [
        ("completed_mean", "completed_sd", "Tasks completed", ""),
        ("total_reward_mean", "total_reward_sd", "Total reward", ""),
        ("mean_response_time_mean", "mean_response_time_sd", "Mean response time (steps)", "lower is better"),
    ]
    for ax, (mean_key, sd_key, title, note) in zip(axes, metrics):
        means = [r[mean_key] for r in summary_rows]
        sds = [r[sd_key] for r in summary_rows]
        ax.bar(modes, means, yerr=sds, capsize=3, color=colors[: len(modes)])
        ax.set_title(title)
        ax.set_ylabel(note if note else "mean ± SD across seeds")
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", alpha=0.25)
        for i, value in enumerate(means):
            ax.text(i, value, f"{value:.1f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("Multi-agent coordination ABM: strategy comparison (mean ± SD)", y=1.02)
    fig.tight_layout()
    fig.savefig(outdir / "comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    if "adaptive" in histories and histories["adaptive"]:
        hist = histories["adaptive"]
        steps = list(range(len(hist[0])))
        cnp_share = [
            sum(h[s]["contract_net_agents"] for h in hist) / len(hist) for s in steps
        ]
        greedy_share = [
            sum(h[s]["greedy_agents"] for h in hist) / len(hist) for s in steps
        ]
        fig, ax = plt.subplots(figsize=(8, 3.8))
        ax.plot(steps, cnp_share, label="Agents choosing Contract Net", color="#f58518")
        ax.plot(steps, greedy_share, label="Agents choosing Greedy", color="#4c78a8")
        ax.set_xlabel("Simulation step")
        ax.set_ylabel("Mean number of agents (of 8)")
        ax.set_title("Adaptive strategy selection over time (mean across seeds)")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(outdir / "learning_curve.png", dpi=160, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--outdir", type=Path, default=Path("results"))
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    _, payload = run_suite(seeds=args.seeds, steps=args.steps, outdir=args.outdir)
    print("\n=== Summary (mean ± SD over seeds) ===")
    for row in payload["summary"]:
        print(
            f"{row['mode']:>12} | completed={row['completed_mean']:.2f}±{row['completed_sd']:.2f} "
            f"| reward={row['total_reward_mean']:.2f}±{row['total_reward_sd']:.2f} "
            f"| response={row['mean_response_time_mean']:.2f} "
            f"| messages={row['messages_mean']:.1f} "
            f"| fairness={row['fairness_jain_mean']:.3f}"
        )
    print(f"\nResults written to {args.outdir.resolve()}")
    if not args.no_plots:
        plot_results(payload["summary"], payload["histories"], args.outdir)


if __name__ == "__main__":
    main()
