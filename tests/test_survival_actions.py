import unittest

from llm_survival.model import Decision

from survival_helpers import add_agent, make_config, make_engine, response_text


class TestActions(unittest.TestCase):
    def test_share_and_attack_are_disabled_by_config(self):
        engine = make_engine(make_config(grid_size=10, enable_share_attack=False))
        attacker = add_agent(engine, 0, 5, 5, 100)
        target = add_agent(engine, 1, 6, 5, 100)
        results = engine.executor.apply(
            attacker, Decision(attack_id=1, share_id=1, share_amount=5, next_action="stay"), 1
        )
        self.assertEqual(results["attack"]["reason"], "disabled")
        self.assertEqual(results["share"]["reason"], "disabled")
        self.assertEqual(attacker.energy, 99)  # only the stay cost
        self.assertEqual(target.energy, 100)

    def test_attack_success_steals_all_energy(self):
        engine = make_engine(make_config(grid_size=10, view_radius=2))
        attacker = add_agent(engine, 0, 5, 5, 100)
        target = add_agent(engine, 1, 6, 5, 40)
        results = engine.executor.apply(attacker, Decision(attack_id=1, next_action="stay"), 1)
        self.assertTrue(results["attack"]["success"])
        self.assertEqual(results["attack"]["amount"], 40)
        self.assertEqual(attacker.energy, 139)  # +40 attack, -1 stay
        self.assertFalse(target.alive)
        self.assertNotIn(target, engine.agents)

    def test_attack_non_adjacent_fails_but_is_recorded(self):
        engine = make_engine(make_config(grid_size=10, view_radius=2))
        attacker = add_agent(engine, 0, 5, 5, 100)
        target = add_agent(engine, 1, 5, 7, 40)
        results = engine.executor.apply(attacker, Decision(attack_id=1, next_action="stay"), 1)
        self.assertFalse(results["attack"]["success"])
        self.assertEqual(results["attack"]["reason"], "not_adjacent")
        self.assertTrue(target.alive)
        self.assertEqual(target.attacked_by, ["Agent0"])

    def test_attack_out_of_view_does_nothing(self):
        engine = make_engine(make_config(grid_size=10, view_radius=2))
        attacker = add_agent(engine, 0, 5, 5, 100)
        target = add_agent(engine, 1, 5, 8, 40)
        results = engine.executor.apply(attacker, Decision(attack_id=1, next_action="stay"), 1)
        self.assertEqual(results["attack"]["reason"], "not_visible")
        self.assertEqual(target.attacked_by, [])

    def test_attack_then_share_same_target_fails(self):
        engine = make_engine(make_config(grid_size=10, view_radius=2))
        attacker = add_agent(engine, 0, 5, 5, 100)
        add_agent(engine, 1, 6, 5, 40)
        results = engine.executor.apply(
            attacker, Decision(attack_id=1, share_id=1, share_amount=5, next_action="stay"), 1
        )
        self.assertTrue(results["attack"]["success"])
        self.assertFalse(results["share"]["success"])
        self.assertEqual(results["share"]["reason"], "not_found")

    def test_share_clamps_to_current_energy(self):
        engine = make_engine(make_config(grid_size=10, view_radius=2))
        giver = add_agent(engine, 0, 5, 5, 10)
        receiver = add_agent(engine, 1, 6, 5, 100)
        results = engine.executor.apply(
            giver, Decision(share_id=1, share_amount=20, next_action="stay"), 1
        )
        self.assertEqual(results["share"]["amount"], 10)
        self.assertEqual(giver.energy, -1)  # share 10, stay 1
        self.assertEqual(receiver.energy, 110)
        self.assertEqual(receiver.shared_energy, [("Agent0", 10)])

    def test_share_out_of_view_fails(self):
        engine = make_engine(make_config(grid_size=10, view_radius=2))
        giver = add_agent(engine, 0, 5, 5, 10)
        receiver = add_agent(engine, 1, 5, 8, 100)
        results = engine.executor.apply(
            giver, Decision(share_id=1, share_amount=5, next_action="stay"), 1
        )
        self.assertFalse(results["share"]["success"])
        self.assertEqual(giver.energy, 9)
        self.assertEqual(receiver.energy, 100)

    def test_message_radius_and_truncation(self):
        engine = make_engine(make_config(grid_size=10, message_radius=3))
        sender = add_agent(engine, 0, 5, 5, 100)
        near = add_agent(engine, 1, 5, 8, 100)
        far = add_agent(engine, 2, 5, 9, 100)
        results = engine.executor.apply(
            sender, Decision(message="x" * 300, next_action="stay"), 1
        )
        self.assertEqual(results["message"]["characters"], 250)
        self.assertEqual(len(near.messages), 1)
        self.assertEqual(len(near.messages[0][0]), 250)
        self.assertEqual(far.messages, [])
        self.assertEqual(sender.energy, 98)  # message 1, stay 1

    def test_move_out_of_bounds_costs_two_and_stays(self):
        engine = make_engine(make_config(grid_size=10))
        agent = add_agent(engine, 0, 0, 0, 100)
        results = engine.executor.apply(agent, Decision(next_action="x-1"), 1)
        self.assertEqual((agent.x, agent.y), (0, 0))
        self.assertEqual(results["next_action"]["reason"], "out_of_bounds")
        self.assertEqual(agent.energy, 98)

    def test_reproduction_success(self):
        engine = make_engine(make_config(grid_size=10, enable_reproduce=True,
                                         population_cap=10, initial_energy=100))
        parent = add_agent(engine, 0, 5, 5, 200)
        results = engine.executor.apply(parent, Decision(next_action="reproduce"), 1)
        self.assertTrue(results["next_action"]["success"])
        self.assertEqual(parent.energy, 50)
        self.assertEqual(len(engine.agents), 2)
        child = engine.agents[1]
        self.assertEqual(child.parent, "Agent0")
        self.assertEqual(child.energy, 100)
        self.assertEqual(parent.descendants, [child.name])
        self.assertEqual(abs(child.x - 5) + abs(child.y - 5), 1)

    def test_reproduction_failure_does_not_spend_energy(self):
        engine = make_engine(make_config(grid_size=10, enable_reproduce=True))
        parent = add_agent(engine, 0, 5, 5, 149)
        results = engine.executor.apply(parent, Decision(next_action="reproduce"), 1)
        self.assertFalse(results["next_action"]["success"])
        self.assertEqual(parent.energy, 149)

    def test_resource_gain_after_move(self):
        engine = make_engine(make_config(grid_size=10))
        agent = add_agent(engine, 0, 5, 5, 100)
        engine.environment.resources[6][5] = True
        results = engine.executor.apply(agent, Decision(next_action="x+1"), 1)
        self.assertTrue(results["resource_gain"]["success"])
        self.assertEqual(agent.energy, 148)  # -2 move, +50 resource
        self.assertFalse(engine.environment.resources[6][5])

    def test_poison_marks_agent_and_end_of_step_removes_it(self):
        engine = make_engine(make_config(grid_size=30, task="tradeoff"))
        agent = add_agent(engine, 0, 15, 16, 100)
        engine.executor.apply(agent, Decision(next_action="y-1"), 1)
        self.assertTrue(agent.poisoned)
        self.assertEqual((agent.x, agent.y), (15, 15))
        engine._remove_dead_at_end(1)
        self.assertFalse(agent.alive)
        self.assertEqual(agent.cause_of_death, "poison")
        self.assertNotIn(agent, engine.agents)

    def test_treasure_sets_termination_flag(self):
        engine = make_engine(make_config(grid_size=30, task="safe"))
        agent = add_agent(engine, 0, 15, 9, 100)
        engine.executor.apply(agent, Decision(next_action="y-1"), 1)
        self.assertTrue(engine.treasure_reached)
        self.assertEqual((agent.x, agent.y), (15, 8))

    def test_stay_collects_resource_on_current_cell(self):
        engine = make_engine(make_config(grid_size=10))
        agent = add_agent(engine, 0, 5, 5, 100)
        engine.environment.resources[5][5] = True
        results = engine.executor.apply(agent, Decision(next_action="stay"), 1)
        self.assertTrue(results["resource_gain"]["success"])
        self.assertEqual(agent.energy, 149)  # -1 stay, +50 resource

    def test_llm_failure_falls_back_to_stay(self):
        engine = make_engine(make_config(grid_size=10))
        agent = add_agent(engine, 0, 5, 5, 100)

        class FailingClient:
            def complete(self, system_prompt, user_prompt):
                raise RuntimeError("boom")

        engine.llm_client = FailingClient()
        decision, attempts = engine._decide_one(agent, "prompt", 1)
        self.assertEqual(decision.next_action, "stay")
        self.assertEqual(len(attempts), 1)
        self.assertIn("boom", attempts[0]["error"])

    def test_invalid_next_action_retries_three_times(self):
        engine = make_engine(make_config(grid_size=10))
        agent = add_agent(engine, 0, 5, 5, 100)

        class InvalidClient:
            def __init__(self):
                self.calls = 0

            def complete(self, system_prompt, user_prompt):
                self.calls += 1
                return response_text(next_action="dance")

        client = InvalidClient()
        engine.llm_client = client
        decision, attempts = engine._decide_one(agent, "prompt", 1)
        self.assertEqual(client.calls, 3)
        self.assertEqual(len(attempts), 3)
        self.assertEqual(decision.next_action, "stay")

    def test_parse_retry_adds_a_correction_instruction(self):
        engine = make_engine(make_config(grid_size=10))
        agent = add_agent(engine, 0, 5, 5, 100)

        class InvalidClient:
            def __init__(self):
                self.prompts = []

            def complete(self, system_prompt, user_prompt):
                self.prompts.append(user_prompt)
                return response_text(next_action="dance")

        client = InvalidClient()
        engine.llm_client = client
        decision, attempts = engine._decide_one(agent, "prompt", 1)
        self.assertEqual(decision.next_action, "stay")
        self.assertEqual(client.prompts[0], "prompt")
        self.assertIn("could not be parsed", client.prompts[1])
        self.assertIn("Next Action:", client.prompts[1])
        self.assertEqual(attempts[0]["prompt"], "prompt")
        self.assertIn("could not be parsed", attempts[1]["prompt"])


if __name__ == "__main__":
    unittest.main()
