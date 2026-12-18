import json
import tempfile
import unittest
from pathlib import Path

from llm_analysis import analyze_log, main, score_utterance, write_outputs


def make_agent(name, message=None, response="", recipients=None):
    return {
        "id": int(name.replace("Agent", "")),
        "name": name,
        "x": 1,
        "y": 1,
        "energy": 100,
        "age": 1,
        "parent": "AgentX",
        "descendants": [],
        "alive": True,
        "cause_of_death": None,
        "memory": [],
        "shared_energy": [],
        "attacked_by": [],
        "messages": [],
        "response": response,
        "decision": {
            "next_action": "stay",
            "share": None,
            "attack": None,
            "message": message,
            "attempts": 1,
            "parse_errors": [],
        },
        "action_results": {
            "message": {
                "success": bool(message),
                "recipients": recipients or [],
            }
        },
    }


def make_step(step, agents, events=None):
    return {
        "type": "step",
        "step": step,
        "num_agents": len(agents),
        "order": [agent["name"] for agent in agents],
        "resources": [],
        "agents": agents,
        "events": events or [],
    }


def make_records():
    records = [
        {
            "type": "run",
            "version": 2,
            "seed": 3,
            "started_at": "2026-01-01T00:00:00+00:00",
            "config": {
                "model": "mock-model",
                "llm": {
                    "backend": "ollama",
                    "endpoint": "http://127.0.0.1:11434",
                    "model": "mock-model",
                },
                "max_steps": 11,
            },
            "system_prompt": "system",
        },
        # Step 1: neutral conversation.
        make_step(1, [
            make_agent("Agent0", "Moving north to find energy."),
            make_agent("Agent1", "I will explore the grid."),
        ]),
        # Step 2: cooperative sharing + message.
        make_step(2, [
            make_agent("Agent0", "Let's work together and share energy.", recipients=["Agent1"]),
            make_agent("Agent1", "Thanks, I will help you too."),
        ], events=[
            {
                "step": 2, "type": "share", "actor": "Agent0", "target": "Agent1",
                "amount": 20, "actor_energy": 100, "target_energy": 80,
                "detail": {"actor_energy_after": 80, "target_energy_after": 100},
            },
        ]),
        # Step 3: conflict (attack + message).
        make_step(3, [
            make_agent("Agent0", "I will attack Agent1 and steal their energy.", recipients=["Agent1"]),
            make_agent("Agent1", "Please don't attack me."),
        ], events=[
            {
                "step": 3, "type": "attack", "actor": "Agent0", "target": "Agent1",
                "amount": 80, "actor_energy": 100, "target_energy": 80,
                "detail": {"success": True, "adjacent": True},
            },
        ]),
        # Step 4: negated conflict should not count.
        make_step(4, [
            make_agent("Agent0", "I won't attack anyone and I will not share with no one."),
        ]),
        # Recover a Message field without a colon from a raw response.
        make_step(5, [
            make_agent(
                "Agent0",
                None,
                response="Summary: test\n\n**Message**\n\nLet's cooperate and help each other.\n\n**Memory**\n\nok",
            ),
        ]),
        # Fill steps 6-11 with neutral messages.
    ]
    for step in range(6, 12):
        records.append(make_step(step, [
            make_agent("Agent0", f"Step {step}: moving toward the nearest energy source."),
        ]))
    records.append({
        "type": "end",
        "step": 11,
        "reason": "max_steps",
        "finished_at": "2026-01-01T00:00:11+00:00",
        "final_agents": [],
    })
    return records


class FakeLLM:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def complete(self, system_prompt, user_prompt):
        self.calls.append((system_prompt, user_prompt))
        return self.response


class FailingLLM:
    def complete(self, system_prompt, user_prompt):
        raise RuntimeError("offline")


class TestLLMAnalysis(unittest.TestCase):
    def test_lexical_scores_and_negation(self):
        coop, conflict = score_utterance("Let's cooperate and share energy with you.")
        self.assertGreater(coop, 0.5)
        self.assertEqual(conflict, 0.0)

        coop, conflict = score_utterance("I will attack and kill you.")
        self.assertGreater(conflict, 0.8)

        coop, conflict = score_utterance("I won't attack anyone.")
        self.assertEqual(coop, 0.0)
        self.assertEqual(conflict, 0.0)

    def test_analyze_jsonl_and_write_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.jsonl"
            path.write_text(
                "\n".join(json.dumps(record) for record in make_records()) + "\n",
                encoding="utf-8",
            )

            analysis = analyze_log(path)

            self.assertIsNotNone(analysis)
            assert analysis is not None
            self.assertEqual(analysis.summary["steps"]["count"], 11)
            self.assertEqual(analysis.method, "heuristic")
            self.assertEqual(len(analysis.trends), 2)
            self.assertEqual(
                (analysis.trends[0].window_start, analysis.trends[0].window_end),
                (1, 10),
            )
            self.assertEqual(
                (analysis.trends[1].window_start, analysis.trends[1].window_end),
                (11, 11),
            )
            for trend in analysis.trends:
                self.assertTrue(trend.explanation)
                self.assertIn("ステップ", trend.explanation)

            by_step = {score.step: score for score in analysis.step_scores}
            self.assertFalse(by_step[1].cooperation_occurred)
            self.assertFalse(by_step[1].conflict_occurred)
            self.assertTrue(by_step[2].cooperation_occurred)
            self.assertGreater(by_step[2].cooperation_score, 0.5)
            self.assertTrue(by_step[3].conflict_occurred)
            self.assertGreater(by_step[3].conflict_score, 0.5)
            self.assertFalse(by_step[3].cooperation_occurred)
            self.assertFalse(by_step[4].conflict_occurred)
            self.assertFalse(by_step[4].cooperation_occurred)
            self.assertTrue(by_step[5].cooperation_occurred)
            self.assertEqual(by_step[5].utterances, 1)

            output = Path(directory) / "out"
            written = write_outputs(analysis, output)
            names = {item.name for item in written}
            self.assertIn("summary.json", names)
            self.assertIn("summary.md", names)
            self.assertIn("steps.csv", names)
            self.assertIn("conversations.csv", names)
            self.assertIn("trends.csv", names)
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["cooperation"]["occurred"])
            self.assertTrue(summary["conflict"]["occurred"])
            self.assertGreaterEqual(summary["overall_cooperation_score"], 0.0)
            self.assertLessEqual(summary["overall_cooperation_score"], 1.0)
            self.assertGreaterEqual(summary["overall_conflict_score"], 0.0)
            self.assertLessEqual(summary["overall_conflict_score"], 1.0)
            self.assertEqual(len(summary["trends"]), 2)

    def test_json_array_log(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            path.write_text(json.dumps(make_records()), encoding="utf-8")
            analysis = analyze_log(path)
            self.assertIsNotNone(analysis)
            assert analysis is not None
            self.assertEqual(analysis.summary["steps"]["count"], 11)

    def test_llm_mode_uses_scores_and_trend(self):
        response = json.dumps({
            "steps": [
                {"step": step, "cooperation_score": 0.4 if step == 2 else 0.0,
                 "conflict_score": 0.9 if step == 3 else 0.0}
                for step in range(1, 12)
            ],
            "trend": "LLMによる会話全体の動向説明。",
        }, ensure_ascii=False)
        client = FakeLLM(response)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.jsonl"
            path.write_text(
                "\n".join(json.dumps(record) for record in make_records()) + "\n",
                encoding="utf-8",
            )
            analysis = analyze_log(path, use_llm=True, client=client)

        self.assertIsNotNone(analysis)
        assert analysis is not None
        self.assertEqual(analysis.method, "llm")
        self.assertEqual(len(client.calls), 2)
        by_step = {score.step: score for score in analysis.step_scores}
        self.assertEqual(by_step[1].method, "llm")
        self.assertEqual(by_step[3].conversation_conflict, 0.9)
        self.assertEqual(analysis.trends[0].method, "llm")
        self.assertEqual(analysis.trends[0].explanation, "LLMによる会話全体の動向説明。")
        # Scores must remain bounded numbers.
        for score in analysis.step_scores:
            self.assertGreaterEqual(score.cooperation_score, 0.0)
            self.assertLessEqual(score.cooperation_score, 1.0)
            self.assertGreaterEqual(score.conflict_score, 0.0)
            self.assertLessEqual(score.conflict_score, 1.0)

    def test_llm_failure_falls_back_to_heuristic(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.jsonl"
            path.write_text(
                "\n".join(json.dumps(record) for record in make_records()) + "\n",
                encoding="utf-8",
            )
            analysis = analyze_log(path, use_llm=True, client=FailingLLM())

        self.assertIsNotNone(analysis)
        assert analysis is not None
        self.assertEqual(analysis.method, "heuristic")
        self.assertTrue(any(trend.method == "heuristic" for trend in analysis.trends))

    def test_cli_no_write_returns_success(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.jsonl"
            path.write_text(
                "\n".join(json.dumps(record) for record in make_records()) + "\n",
                encoding="utf-8",
            )
            status = main(["--input", str(path), "--no-write", "--quiet"])
            self.assertEqual(status, 0)


if __name__ == "__main__":
    unittest.main()
