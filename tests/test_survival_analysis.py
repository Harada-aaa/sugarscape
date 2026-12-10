import json
import tempfile
import unittest
from pathlib import Path

from survival_analysis import analyze_log, write_outputs


def make_records() -> list[dict]:
    return [
        {
            "type": "run",
            "version": 2,
            "seed": 7,
            "started_at": "2026-01-01T00:00:00+00:00",
            "config": {"grid_size": 5, "n_initial_agents": 2, "max_steps": 2},
            "system_prompt": "system",
        },
        {
            "type": "llm",
            "step": 1,
            "agent": "Agent0",
            "attempt": 1,
            "user": "u" * 10,
            "response": "r" * 20,
            "error": None,
            "latency_ms": 10.0,
        },
        {
            "type": "llm",
            "step": 1,
            "agent": "Agent1",
            "attempt": 2,
            "user": "u" * 20,
            "response": "r" * 30,
            "error": None,
            "latency_ms": 30.0,
        },
        {
            "type": "step",
            "step": 1,
            "num_agents": 2,
            "resources": [[1, 1]],
            "agents": [
                {
                    "id": 0, "name": "Agent0", "x": 0, "y": 0, "energy": 99,
                    "age": 1, "parent": "AgentX", "descendants": [],
                    "alive": True, "cause_of_death": None,
                    "prompt": "p" * 10, "response": "r" * 20,
                    "decision": {"next_action": "stay", "attempts": 1,
                                 "parse_errors": []},
                },
                {
                    "id": 1, "name": "Agent1", "x": 1, "y": 1, "energy": 148,
                    "age": 1, "parent": "AgentX", "descendants": [],
                    "alive": True, "cause_of_death": None,
                    "prompt": "p" * 20, "response": "r" * 30,
                    "decision": {"next_action": "stay", "attempts": 2,
                                 "parse_errors": ["next action invalid"]},
                },
            ],
            "events": [
                {
                    "step": 1, "type": "stay", "actor": "Agent0", "target": None,
                    "amount": 1, "actor_energy": 100, "target_energy": None,
                    "detail": {"cost": 1, "reason": "ok"},
                },
                {
                    "step": 1, "type": "resource_gain", "actor": "Agent1",
                    "target": None, "amount": 50, "actor_energy": 99,
                    "target_energy": None,
                    "detail": {"position": [1, 1], "energy_after": 149},
                },
            ],
        },
        {
            "type": "step",
            "step": 2,
            "num_agents": 2,
            "resources": [[2, 2]],
            "agents": [
                {
                    "id": 0, "name": "Agent0", "x": 0, "y": 0, "energy": 98,
                    "age": 2, "parent": "AgentX", "descendants": [],
                    "alive": True, "cause_of_death": None,
                    "prompt": "p" * 10, "response": "r" * 20,
                    "decision": {"next_action": "stay", "attempts": 1,
                                 "parse_errors": []},
                },
                {
                    "id": 1, "name": "Agent1", "x": 1, "y": 1, "energy": 0,
                    "age": 2, "parent": "AgentX", "descendants": [],
                    "alive": False, "cause_of_death": "attack",
                    "prompt": None, "response": None, "decision": None,
                },
            ],
            "events": [
                {
                    "step": 2, "type": "attack", "actor": "Agent0",
                    "target": "Agent1", "amount": 148, "actor_energy": 99,
                    "target_energy": 148,
                    "detail": {"success": True, "adjacent": True},
                },
                {
                    "step": 2, "type": "death", "actor": "Agent1",
                    "target": "Agent0", "amount": None, "actor_energy": 0,
                    "target_energy": 247,
                    "detail": {"cause": "attack", "killer": "Agent0"},
                },
            ],
        },
        {
            "type": "end",
            "step": 2,
            "reason": "max_steps",
            "finished_at": "2026-01-01T00:00:02+00:00",
            "final_agents": [
                {
                    "id": 0, "name": "Agent0", "x": 0, "y": 0, "energy": 98,
                    "age": 2, "parent": "AgentX", "descendants": [],
                    "alive": True, "cause_of_death": None,
                },
                {
                    "id": 1, "name": "Agent1", "x": 1, "y": 1, "energy": 0,
                    "age": 2, "parent": "AgentX", "descendants": [],
                    "alive": False, "cause_of_death": "attack",
                },
            ],
        },
    ]


class TestSurvivalAnalysis(unittest.TestCase):
    def test_analyze_jsonl_log(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.jsonl"
            path.write_text(
                "\n".join(json.dumps(record) for record in make_records()) + "\n",
                encoding="utf-8",
            )

            analysis = analyze_log(path)

            self.assertIsNotNone(analysis)
            assert analysis is not None
            summary = analysis.summary
            self.assertEqual(summary["steps"]["count"], 2)
            self.assertEqual(summary["population"]["initial"], 2)
            self.assertEqual(summary["population"]["final"], 1)
            self.assertEqual(summary["population"]["births"], 0)
            self.assertEqual(summary["population"]["deaths"], 1)
            self.assertEqual(summary["events"]["attack"]["successes"], 1)
            self.assertEqual(summary["events"]["death_causes"], {"attack": 1})
            self.assertEqual(summary["llm"]["calls"], 2)
            self.assertEqual(summary["llm"]["retries"], 1)
            self.assertEqual(summary["llm"]["parse_error_agents"], 1)
            self.assertEqual(analysis.timeseries[1]["population"], 1)
            self.assertEqual(analysis.agent_rows[1]["cause_of_death"], "attack")
            self.assertEqual(analysis.occupancy[0][0], 2)

    def test_json_array_log_and_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            path.write_text(json.dumps(make_records()), encoding="utf-8")

            analysis = analyze_log(path)

            self.assertIsNotNone(analysis)
            assert analysis is not None
            output = Path(directory) / "out"
            written = write_outputs(analysis, output, plots=False)
            names = {item.name for item in written}

            self.assertIn("summary.json", names)
            self.assertIn("summary.md", names)
            self.assertIn("timeseries.csv", names)
            self.assertIn("agents.csv", names)
            self.assertIn("events.csv", names)
            self.assertIn("interactions.csv", names)
            self.assertIn("llm_calls.csv", names)
            self.assertFalse(any(name.endswith(".png") for name in names))
            self.assertTrue((output / "summary.json").exists())
            self.assertTrue((output / "summary.md").exists())

            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["run"]["seed"], 7)
            self.assertEqual(summary["population"]["final"], 1)

    def test_non_survival_log_is_skipped(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "other.json"
            path.write_text(json.dumps([{"timestep": 1, "population": 3}]),
                            encoding="utf-8")
            self.assertIsNone(analyze_log(path))


if __name__ == "__main__":
    unittest.main()
