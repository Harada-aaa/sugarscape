import json
import os
import tempfile
import unittest

from llm_survival.config import SurvivalConfig
from llm_survival.engine import SurvivalEngine
from llm_survival.llm import MockClient, ReplayClient
from llm_survival.logging import NullLogger
from llm_survival.model import Agent

from survival_helpers import add_agent, make_config, response_text


def state(engine):
    return [
        (agent.name, agent.x, agent.y, agent.energy, agent.age,
         agent.parent, agent.alive, tuple(agent.descendants))
        for agent in engine.all_agents
    ]


class TestEngine(unittest.TestCase):
    def test_run_completes_and_logs_required_records(self):
        with tempfile.TemporaryDirectory() as directory:
            log_path = os.path.join(directory, "run.jsonl")
            config = make_config(grid_size=5, max_steps=2, n_initial_agents=2,
                                 resource_layout="none", logfile=log_path)
            engine = SurvivalEngine(config, MockClient(response_text()))
            result = engine.run()
            self.assertEqual(result["reason"], "max_steps")
            self.assertEqual(result["step"], 2)
            self.assertEqual(result["population"], 2)

            with open(log_path, encoding="utf-8") as log_file:
                records = [json.loads(line) for line in log_file if line.strip()]

            types = [record["type"] for record in records]
            self.assertEqual(types[0], "run")
            self.assertEqual(types[-1], "end")
            self.assertEqual(types.count("step"), 2)
            self.assertEqual(types.count("llm"), 4)

            run_record = records[0]
            self.assertEqual(run_record["seed"], config.seed)
            self.assertIn("system_prompt", run_record)
            self.assertIn("config", run_record)

            step_records = [record for record in records if record["type"] == "step"]
            for step_record in step_records:
                self.assertEqual(len(step_record["agents"]), 2)
                self.assertTrue(all(agent["prompt"] for agent in step_record["agents"]))
                self.assertIn("resources", step_record)

    def test_deterministic_under_same_seed_and_mock(self):
        config = make_config(grid_size=6, max_steps=3, n_initial_agents=4,
                             resource_layout="uniform", spawn_prob=0.1, seed=99)
        engine_a = SurvivalEngine(config, MockClient(response_text()), logger=NullLogger())
        engine_a.run()
        engine_b = SurvivalEngine(config, MockClient(response_text()), logger=NullLogger())
        engine_b.run()
        self.assertEqual(state(engine_a), state(engine_b))

    def test_treasure_terminates_on_arrival(self):
        config = make_config(grid_size=30, task="safe", max_steps=20,
                             n_initial_agents=1, resource_layout="none")
        engine = SurvivalEngine(
            config, MockClient(response_text(next_action="y-1")), logger=NullLogger()
        )
        result = engine.run()
        self.assertEqual(result["reason"], "treasure")
        self.assertEqual(result["step"], 14)
        self.assertEqual((engine.agents[0].x, engine.agents[0].y), (15, 8))

    def test_poison_kills_before_treasure_in_tradeoff(self):
        config = make_config(grid_size=30, task="tradeoff", max_steps=20,
                             n_initial_agents=1, resource_layout="none")
        engine = SurvivalEngine(
            config, MockClient(response_text(next_action="y-1")), logger=NullLogger()
        )
        result = engine.run()
        self.assertEqual(result["reason"], "extinction")
        self.assertEqual(result["step"], 7)
        self.assertEqual(engine.all_agents[0].cause_of_death, "poison")

    def test_no_agents_terminates_extinction(self):
        config = make_config(grid_size=5, max_steps=5, n_initial_agents=0)
        engine = SurvivalEngine(config, MockClient(response_text()), logger=NullLogger())
        result = engine.run()
        self.assertEqual(result["reason"], "extinction")
        self.assertEqual(result["step"], 0)

    def test_zero_max_steps(self):
        config = make_config(grid_size=5, max_steps=0, n_initial_agents=1)
        engine = SurvivalEngine(config, MockClient(response_text()), logger=NullLogger())
        result = engine.run()
        self.assertEqual(result["reason"], "max_steps")
        self.assertEqual(result["step"], 0)

    def test_message_is_seen_on_the_next_step_prompt(self):
        with tempfile.TemporaryDirectory() as directory:
            log_path = os.path.join(directory, "message.jsonl")
            config = make_config(grid_size=5, max_steps=2, n_initial_agents=0,
                                 message_radius=3, resource_layout="none",
                                 logfile=log_path)

            def respond(system_prompt, user_prompt):
                if "Name: Agent0" in user_prompt:
                    return response_text(message="hello there")
                return response_text(message="none")

            engine = SurvivalEngine(config, MockClient(respond))
            engine.initialize()
            add_agent(engine, 0, 2, 2, 100)
            add_agent(engine, 1, 2, 4, 100)
            engine.run()

            with open(log_path, encoding="utf-8") as log_file:
                records = [json.loads(line) for line in log_file if line.strip()]
            steps = [record for record in records if record["type"] == "step"]
            step_two = steps[1]
            agent_one = next(a for a in step_two["agents"] if a["name"] == "Agent1")
            self.assertIn('"hello there" (from Agent0)', agent_one["prompt"])

    def test_attack_inbox_is_seen_on_the_next_step_prompt(self):
        with tempfile.TemporaryDirectory() as directory:
            log_path = os.path.join(directory, "attack.jsonl")
            config = make_config(grid_size=5, max_steps=2, n_initial_agents=0,
                                 view_radius=2, resource_layout="none",
                                 logfile=log_path)

            def respond(system_prompt, user_prompt):
                if "Name: Agent0" in user_prompt:
                    return response_text(attack="1")
                return response_text()

            engine = SurvivalEngine(config, MockClient(respond))
            engine.initialize()
            add_agent(engine, 0, 1, 1, 100)
            add_agent(engine, 1, 1, 3, 100)
            engine.run()

            with open(log_path, encoding="utf-8") as log_file:
                records = [json.loads(line) for line in log_file if line.strip()]
            steps = [record for record in records if record["type"] == "step"]
            step_two = steps[1]
            agent_one = next(a for a in step_two["agents"] if a["name"] == "Agent1")
            self.assertIn("Attacked by: [Agent0]", agent_one["prompt"])

    def test_memory_is_used_on_the_next_step(self):
        with tempfile.TemporaryDirectory() as directory:
            log_path = os.path.join(directory, "memory.jsonl")
            config = make_config(grid_size=5, max_steps=2, n_initial_agents=1,
                                 resource_layout="none", logfile=log_path)
            memories = iter(["first memory", "second memory"])

            def respond(system_prompt, user_prompt):
                return response_text(memory=next(memories, "later memory"))

            engine = SurvivalEngine(config, MockClient(respond))
            engine.run()

            with open(log_path, encoding="utf-8") as log_file:
                records = [json.loads(line) for line in log_file if line.strip()]
            steps = [record for record in records if record["type"] == "step"]
            step_two_agent = steps[1]["agents"][0]
            self.assertIn("1 step(s) ago: first memory", step_two_agent["prompt"])

    def test_step_api_and_snapshot(self):
        config = make_config(grid_size=5, max_steps=2, n_initial_agents=2,
                             resource_layout="none")
        engine = SurvivalEngine(config, MockClient(response_text()), logger=NullLogger())
        engine.initialize()

        initial = engine.snapshot()
        self.assertEqual(initial["step"], 0)
        self.assertEqual(initial["population"], 2)
        self.assertEqual(len(initial["agents"]), 2)
        self.assertFalse(initial["terminated"])
        self.assertIn("resources", initial)
        self.assertIn("poison", initial)

        first = engine.step()
        self.assertIsNone(first["reason"])
        self.assertEqual(engine.snapshot()["step"], 1)
        self.assertEqual(engine.snapshot()["population"], 2)

        second = engine.step()
        self.assertEqual(second["reason"], "max_steps")
        self.assertEqual(second["step"], 2)
        self.assertTrue(engine.terminated)

        # Calling step after termination is a no-op.
        third = engine.step()
        self.assertEqual(third["reason"], "max_steps")
        self.assertEqual(engine.snapshot()["step"], 2)
        engine.close()

    def test_snapshot_includes_task_terrain_and_memory(self):
        config = make_config(grid_size=30, task="tradeoff", max_steps=1,
                             n_initial_agents=1, resource_layout="none")
        engine = SurvivalEngine(
            config, MockClient(response_text(memory="remembered")),
            logger=NullLogger(),
        )
        engine.initialize()
        engine.step()
        snapshot = engine.snapshot()
        self.assertEqual(snapshot["treasure"], [15, 8])
        self.assertTrue(any(item == [15, 15] for item in snapshot["poison"]))
        agent = snapshot["agents"][0]
        self.assertEqual(agent["memory"][0]["text"], "remembered")
        self.assertEqual(agent["decision"]["next_action"], "stay")
        engine.close()

    def test_replay_client_reproduces_a_logged_run(self):
        with tempfile.TemporaryDirectory() as directory:
            log_path = os.path.join(directory, "replay.jsonl")
            config = make_config(grid_size=5, max_steps=3, n_initial_agents=2,
                                 resource_layout="uniform", spawn_prob=0.1,
                                 logfile=log_path, seed=7)
            first = SurvivalEngine(config, MockClient(response_text(next_action="stay")))
            first.run()

            replay_config = make_config(grid_size=5, max_steps=3, n_initial_agents=2,
                                        resource_layout="uniform", spawn_prob=0.1,
                                        seed=7)
            replayed = SurvivalEngine(replay_config, ReplayClient(log_path))
            replayed.run()
            self.assertEqual(state(first), state(replayed))

    def test_json_log_format(self):
        with tempfile.TemporaryDirectory() as directory:
            log_path = os.path.join(directory, "run.json")
            config = make_config(grid_size=5, max_steps=1, n_initial_agents=1,
                                 resource_layout="none", logfile=log_path,
                                 log_format="json")
            engine = SurvivalEngine(config, MockClient(response_text()))
            engine.run()
            with open(log_path, encoding="utf-8") as log_file:
                records = json.load(log_file)
            self.assertIsInstance(records, list)
            self.assertEqual(records[0]["type"], "run")
            self.assertEqual(records[-1]["type"], "end")


if __name__ == "__main__":
    unittest.main()
