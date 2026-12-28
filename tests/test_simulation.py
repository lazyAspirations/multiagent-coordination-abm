"""Unit tests for the ABM (run with: python -m unittest discover -s tests)."""

import unittest

from abm import Simulation, SimulationConfig


class TestSimulation(unittest.TestCase):
    def test_deterministic(self):
        a = Simulation(SimulationConfig(mode="adaptive", seed=42, steps=40)).run()
        b = Simulation(SimulationConfig(mode="adaptive", seed=42, steps=40)).run()
        self.assertEqual(a["completed"], b["completed"])
        self.assertEqual(a["total_reward"], b["total_reward"])
        self.assertEqual(a["messages"], b["messages"])

    def test_accounting_identities(self):
        for mode in ("random", "greedy", "contract_net", "adaptive"):
            result = Simulation(SimulationConfig(mode=mode, seed=3, steps=80)).run()
            self.assertGreaterEqual(result["completed"], 0)
            self.assertGreaterEqual(result["expired"], 0)
            self.assertEqual(result["total_reward"] >= 0, True)
            self.assertGreaterEqual(result["fairness_jain"], 0.0)
            self.assertLessEqual(result["fairness_jain"], 1.0)
            self.assertEqual(sum(result["per_agent_completions"]), result["completed"])
            if mode == "contract_net":
                self.assertGreater(result["messages"], 0)
            if mode == "random":
                # random walk does not use task-driven movement/messages
                self.assertEqual(result["messages"], 0)

    def test_adaptive_selections(self):
        result = Simulation(SimulationConfig(mode="adaptive", seed=7, steps=60)).run()
        selections = result["greedy_selections"] + result["contract_net_selections"]
        # Agents choose a strategy only when they become idle (no current target).
        self.assertGreater(selections, 0)
        self.assertLessEqual(selections, SimulationConfig().n_agents * 60)
        self.assertIn("q_greedy", result)
        self.assertIn("q_contract_net", result)


if __name__ == "__main__":
    unittest.main()
