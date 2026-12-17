import json
import unittest
from unittest.mock import MagicMock

import agent
import sugarscape


class TestEnergyActions(unittest.TestCase):
    def test_parse_share_and_attack_actions(self):
        self.assertEqual(
            agent.parseEnergyAction("Share: 7-12"),
            {"action": "share", "target": 7, "amount": 12},
        )
        self.assertEqual(
            agent.parseEnergyAction("Attack: 3"),
            {"action": "attack", "target": 3},
        )

    def test_parse_other_energy_actions(self):
        self.assertEqual(agent.parseEnergyAction("Move: 4-5"), {"action": "move", "x": 4, "y": 5})
        self.assertEqual(agent.parseEnergyAction("Stay"), {"action": "stay"})
        self.assertEqual(agent.parseEnergyAction("Reproduce"), {"action": "reproduce"})
        self.assertEqual(
            agent.parseEnergyAction("Message: 2-Hello there"),
            {"action": "message", "target": 2, "text": "Hello there"},
        )
        self.assertIsNone(agent.parseEnergyAction("not an action"))


class TestEnergySimulation(unittest.TestCase):
    def _create_test_sugarscape(self, energyEnabled=True):
        with open("config/default.json") as f:
            data = json.load(f)
        config = data["sugarscapeOptions"].copy()
        config.update({
            "agentEnergyMessageCost": 1,
            "agentEnergyMovementCost": 2,
            "agentEnergyPopulationLimit": 60,
            "agentEnergyReproductionCost": 150,
            "agentEnergyStayCost": 1,
            "agentFemaleFertilityAge": [12, 15],
            "agentFemaleInfertilityAge": [30, 40],
            "agentFertilityFactor": [1, 1],
            "agentMaleFertilityAge": [12, 15],
            "agentMaleInfertilityAge": [50, 60],
            "agentSpiceMetabolism": [0, 0],
            "agentStartingEnergy": [100, 100],
            "agentStartingSpice": [100, 100],
            "agentStartingSugar": [100, 100],
            "agentSugarMetabolism": [0, 0],
            "agentTalk": False,
            "energyEnabled": energyEnabled,
            "environmentEnergyPeaks": [],
            "environmentEnergyRegrowRate": 1,
            "environmentHeight": 8,
            "environmentMaxEnergy": 50,
            "environmentWidth": 8,
            "headlessMode": True,
            "agentLogfile": None,
            "logfile": None,
            "seed": 12345,
            "simulationMode": "normal",
            "startingAgents": 0,
        })
        verifiedConfig = sugarscape.verifyConfiguration(config)
        simulation = sugarscape.Sugarscape(verifiedConfig)
        simulation.llmClient = MagicMock()
        return simulation

    def _create_agent_at(self, simulation, agentID, x, y):
        if len(simulation.agentEndowments) == 0:
            simulation.agentEndowments = simulation.randomizeAgentEndowments(10)
        agentConfig = simulation.agentEndowments[agentID % len(simulation.agentEndowments)].copy()
        targetCell = simulation.environment.grid[x][y]
        a = agent.Agent(agentID, 0, targetCell, agentConfig)
        targetCell.agent = a
        simulation.agents.append(a)
        return a

    def test_spending_all_energy_kills_agent(self):
        simulation = self._create_test_sugarscape()
        a = self._create_agent_at(simulation, 1, 1, 1)
        a.energy = 1

        self.assertFalse(a.spendEnergy(1))
        self.assertFalse(a.isAlive())
        self.assertEqual(a.causeOfDeath, "energy")
        self.assertIsNone(a.cell)

        simulation.removeDeadAgents()
        self.assertNotIn(a, simulation.agents)

    def test_stay_and_move_costs(self):
        simulation = self._create_test_sugarscape()
        a = self._create_agent_at(simulation, 1, 1, 1)
        a.energy = 10

        self.assertTrue(a.doEnergyAction("Stay"))
        self.assertEqual(a.energy, 9)
        self.assertTrue(a.doEnergyAction({"action": "move", "x": 2, "y": 1}))
        self.assertEqual(a.energy, 7)
        self.assertEqual((a.cell.x, a.cell.y), (2, 1))

    def test_message_cost(self):
        simulation = self._create_test_sugarscape()
        a = self._create_agent_at(simulation, 1, 1, 1)
        a.energy = 10

        self.assertTrue(a.doEnergyAction("Message: 2-Hello"))
        self.assertEqual(a.energy, 9)

    def test_share_transfers_energy_to_visible_agent(self):
        simulation = self._create_test_sugarscape()
        a = self._create_agent_at(simulation, 1, 1, 1)
        b = self._create_agent_at(simulation, 2, 1, 2)
        a.energy = 10
        b.energy = 5
        a.findCellsInRange()

        self.assertTrue(a.doEnergyAction("Share: 2-4"))
        self.assertEqual(a.energy, 6)
        self.assertEqual(b.energy, 9)

    def test_attack_steals_energy_and_removes_target(self):
        simulation = self._create_test_sugarscape()
        a = self._create_agent_at(simulation, 1, 1, 1)
        b = self._create_agent_at(simulation, 2, 1, 2)
        a.energy = 10
        b.energy = 7
        a.findCellsInRange()

        self.assertTrue(a.doEnergyAction("Attack: 2"))
        self.assertEqual(a.energy, 17)
        self.assertFalse(b.isAlive())
        self.assertEqual(b.causeOfDeath, "combat")
        self.assertIsNone(b.cell)

    def test_timestep_executes_predetermined_energy_action(self):
        simulation = self._create_test_sugarscape()
        a = self._create_agent_at(simulation, 1, 1, 1)
        a.energy = 20

        a.doTimestep(1, predeterminedAction="Stay")

        self.assertEqual(a.energy, 19)
        self.assertEqual(a.runtimeStats["energy"], 19)
        self.assertEqual(a.lastEnergyAction, None)

    def test_energy_source_collection_and_regeneration(self):
        simulation = self._create_test_sugarscape()
        a = self._create_agent_at(simulation, 1, 1, 1)
        sourceCell = a.cell
        sourceCell.maxEnergy = 50
        sourceCell.energy = 50
        a.energy = 10

        self.assertEqual(a.collectEnergyAtCell(), 50)
        self.assertEqual(a.energy, 60)
        self.assertEqual(sourceCell.energy, 0)

        simulation.environment.energyRegrowRate = 5
        simulation.environment.doTimestep(1)
        self.assertEqual(sourceCell.energy, 5)

    def test_reproduction_spends_energy_and_child_starts_alive(self):
        simulation = self._create_test_sugarscape()
        a = self._create_agent_at(simulation, 1, 1, 1)
        b = self._create_agent_at(simulation, 2, 1, 2)
        for candidate in (a, b):
            candidate.age = 20
            candidate.energy = 200
        a.sex = "female"
        a.fertilityAge = 12
        a.infertilityAge = 40
        b.sex = "male"
        b.fertilityAge = 12
        b.infertilityAge = 50

        startingAgents = list(simulation.agents)
        a.doReproduction()

        self.assertEqual(a.energy, 50)
        children = [candidate for candidate in simulation.agents if candidate not in startingAgents]
        self.assertEqual(len(children), 1)
        self.assertGreater(children[0].energy, 0)

    def test_reproduction_requires_enough_energy(self):
        simulation = self._create_test_sugarscape()
        a = self._create_agent_at(simulation, 1, 1, 1)
        b = self._create_agent_at(simulation, 2, 1, 2)
        for candidate in (a, b):
            candidate.age = 20
            candidate.energy = 100
        a.sex = "female"
        a.fertilityAge = 12
        a.infertilityAge = 40
        b.sex = "male"
        b.fertilityAge = 12
        b.infertilityAge = 50

        startingAgents = list(simulation.agents)
        a.doReproduction()

        self.assertEqual(a.energy, 100)
        self.assertEqual(len(simulation.agents), len(startingAgents))

    def test_reproduction_respects_population_limit(self):
        simulation = self._create_test_sugarscape()
        a = self._create_agent_at(simulation, 1, 1, 1)
        b = self._create_agent_at(simulation, 2, 1, 2)
        for candidate in (a, b):
            candidate.age = 20
            candidate.energy = 200
        a.sex = "female"
        a.fertilityAge = 12
        a.infertilityAge = 40
        b.sex = "male"
        b.fertilityAge = 12
        b.infertilityAge = 50
        simulation.configuration["agentEnergyPopulationLimit"] = 2

        startingAgents = list(simulation.agents)
        a.doReproduction()

        self.assertEqual(a.energy, 200)
        self.assertEqual(len(simulation.agents), len(startingAgents))

    def test_energy_disabled_preserves_agents_and_creates_no_sources(self):
        simulation = self._create_test_sugarscape(energyEnabled=False)
        a = self._create_agent_at(simulation, 1, 1, 1)
        a.energy = 1

        self.assertTrue(a.spendEnergy(2))
        self.assertTrue(a.isAlive())
        self.assertEqual(a.energy, 1)
        for column in simulation.environment.grid:
            for candidateCell in column:
                self.assertEqual(candidateCell.energy, 0)
                self.assertEqual(candidateCell.maxEnergy, 0)


if __name__ == "__main__":
    unittest.main()
