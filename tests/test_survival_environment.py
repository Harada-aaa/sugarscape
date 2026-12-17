import random
import unittest

from llm_survival.config import SurvivalConfig
from llm_survival.environment import SurvivalEnvironment, TASK_TREASURE
from llm_survival.model import Agent


class TestSurvivalEnvironment(unittest.TestCase):
    def test_initial_resource_count(self):
        config = SurvivalConfig(grid_size=10, initial_resource_ratio=0.3,
                                resource_layout="uniform")
        env = SurvivalEnvironment(config, random.Random(1))
        env.initialize_resources()
        self.assertEqual(len(env.resource_positions()), 30)

    def test_none_layout_has_no_resources(self):
        config = SurvivalConfig(grid_size=5, resource_layout="none")
        env = SurvivalEnvironment(config, random.Random(1))
        env.initialize_resources()
        env.respawn_resources()
        self.assertEqual(env.resource_positions(), [])

    def test_uniform_respawn_probability_one(self):
        config = SurvivalConfig(grid_size=5, resource_layout="uniform", spawn_prob=1.0)
        env = SurvivalEnvironment(config, random.Random(1))
        env.reset_resources()
        env.respawn_resources()
        self.assertEqual(len(env.resource_positions()), 25)

    def test_dual_gaussian_is_highest_at_centers(self):
        config = SurvivalConfig(
            grid_size=30,
            resource_layout="dual_gaussian",
            dual_gaussian=SurvivalConfig().dual_gaussian,
        )
        env = SurvivalEnvironment(config, random.Random(1))
        self.assertGreater(env.spawn_probability[22][7], env.spawn_probability[15][15])
        self.assertGreater(env.spawn_probability[7][22], env.spawn_probability[15][15])
        self.assertLessEqual(max(max(row) for row in env.spawn_probability), 1.0)

    def test_chebyshev_distance_and_bounds(self):
        config = SurvivalConfig(grid_size=5)
        env = SurvivalEnvironment(config, random.Random(1))
        self.assertEqual(env.distance(0, 0, 2, 2), 2)
        self.assertEqual(env.distance(0, 0, 3, 1), 3)
        self.assertTrue(env.in_bounds(0, 0))
        self.assertFalse(env.in_bounds(-1, 0))
        self.assertEqual(env.cardinal_neighbors(0, 0), [(1, 0), (0, 1)])

    def test_tradeoff_poison_and_treasure(self):
        config = SurvivalConfig(task="tradeoff")
        env = SurvivalEnvironment(config, random.Random(1))
        self.assertEqual(env.treasure, TASK_TREASURE)
        self.assertTrue(env.is_poison(0, 0))
        self.assertTrue(env.is_poison(29, 15))
        self.assertFalse(env.is_poison(0, 16))
        self.assertTrue(env.is_treasure(*TASK_TREASURE))

    def test_safe_has_no_poison(self):
        config = SurvivalConfig(task="safe")
        env = SurvivalEnvironment(config, random.Random(1))
        self.assertEqual(env.treasure, TASK_TREASURE)
        self.assertFalse(env.is_poison(15, 15))

    def test_agents_in_radius_excludes_dead_and_self(self):
        config = SurvivalConfig(grid_size=10, view_radius=2)
        env = SurvivalEnvironment(config, random.Random(1))
        a = Agent(0, 5, 5, 100)
        b = Agent(1, 7, 5, 100)
        c = Agent(2, 8, 5, 100)
        dead = Agent(3, 6, 5, 100)
        dead.alive = False
        found = env.agents_in_radius([a, b, c, dead], 5, 5, 2, exclude=a)
        self.assertEqual([agent.id for agent in found], [1])


if __name__ == "__main__":
    unittest.main()
