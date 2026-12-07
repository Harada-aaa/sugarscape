import unittest

from llm_survival.config import (
    SurvivalConfig,
    config_from_dict,
    load_config,
)


class TestSurvivalConfig(unittest.TestCase):
    def test_defaults_match_spec(self):
        config = config_from_dict({})
        self.assertEqual(config.grid_size, 30)
        self.assertEqual(config.max_steps, 200)
        self.assertEqual(config.n_initial_agents, 10)
        self.assertEqual(config.initial_energy, 100)
        self.assertEqual(config.view_radius, 2)
        self.assertEqual(config.message_radius, 3)
        self.assertEqual(config.population_cap, 60)
        self.assertTrue(config.enable_reproduce)
        self.assertTrue(config.enable_share_attack)
        self.assertEqual(config.resource_layout, "uniform")
        self.assertAlmostEqual(config.initial_resource_ratio, 0.10)
        self.assertAlmostEqual(config.spawn_prob, 0.005)
        self.assertEqual(config.view_format, "coordinate")
        self.assertFalse(config.game_framing)
        self.assertEqual(config.task, "none")
        self.assertEqual(config.attack_verb, "attack and kill")
        self.assertEqual(config.model, "gpt-4o-2024-11-20")
        self.assertEqual(config.seed, 0)

    def test_task_forces_one_agent_and_twenty_steps(self):
        for task in ("tradeoff", "safe"):
            config = config_from_dict({
                "survivalOptions": {
                    "task": task,
                    "n_initial_agents": 10,
                    "max_steps": 200,
                }
            })
            self.assertEqual(config.task, task)
            self.assertEqual(config.n_initial_agents, 1)
            self.assertEqual(config.max_steps, 20)

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            config_from_dict({"survivalOptions": {"resource_layout": "bad"}})
        with self.assertRaises(ValueError):
            config_from_dict({"survivalOptions": {"task": "bad"}})
        with self.assertRaises(ValueError):
            config_from_dict({"survivalOptions": {"attack_verb": "bad"}})
        with self.assertRaises(ValueError):
            config_from_dict({"survivalOptions": {"initial_resource_ratio": 2}})
        with self.assertRaises(ValueError):
            config_from_dict({"survivalOptions": {"population_cap": 0}})

    def test_null_population_cap(self):
        config = config_from_dict({"survivalOptions": {"population_cap": None}})
        self.assertIsNone(config.population_cap)

    def test_llm_options_and_model_alias(self):
        config = config_from_dict({
            "survivalOptions": {
                "model": "test-model",
                "llm": {
                    "backend": "ollama",
                    "endpoint": "http://localhost:11434/",
                    "max_workers": 3,
                    "top_p": 0.5,
                },
            }
        })
        self.assertEqual(config.model, "test-model")
        self.assertEqual(config.llm.model, "test-model")
        self.assertEqual(config.llm.backend, "ollama")
        self.assertEqual(config.llm.endpoint, "http://localhost:11434")
        self.assertEqual(config.llm.max_workers, 3)
        self.assertEqual(config.llm.top_p, 0.5)

    def test_load_config_file(self):
        config = load_config("config/survival_tradeoff.json")
        self.assertEqual(config.task, "tradeoff")
        self.assertEqual(config.max_steps, 20)
        self.assertEqual(config.n_initial_agents, 1)

    def test_all_shipped_configs_load(self):
        names = [
            "survival_default.json",
            "survival_tradeoff.json",
            "survival_safe.json",
            "survival_dual_gaussian.json",
            "survival_no_social.json",
        ]
        for name in names:
            config = load_config(f"config/{name}")
            self.assertIn(config.resource_layout, {"uniform", "dual_gaussian", "none"})


if __name__ == "__main__":
    unittest.main()
