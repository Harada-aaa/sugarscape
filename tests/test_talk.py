import unittest
from unittest.mock import MagicMock, patch
import json
import os
import urllib.error

from clients import vllm_client
from clients import ollama_client
from clients import gemini_client
from clients import jev_client
from clients import kev_client
from clients import nimble_client
from clients import tev_client
import sugarscape
import agent
import cell
import environment


class TestLLMClientsTalk(unittest.TestCase):
    def test_jev_move_prompt_includes_memory_and_conversations(self):
        client = jev_client.JevClient()
        memory = [{"timestep": 1, "conversations": [{"dialogue": [{"message": "I will move east."}]}]}]

        state, question = client._format_agent_state(
            {"id": 1, "memory": memory},
            [{"candidate": 0, "x": 1, "y": 2, "sugar": 2, "spice": 1, "wealth": 3, "distance": 1}]
        )

        self.assertIn("I will move east.", state["agent"])
        self.assertIn("recent memory and conversations", question["instructions"])
        self.assertIn("strictly above 0", question["instructions"])
        self.assertIn("sugar 2 and spice 1 available for collection", question["criteria"]["0"])

    def test_nimble_move_prompt_includes_survival_policy_and_cell_resources(self):
        client = nimble_client.NimbleClient()
        faction_state = [{
            "agent": {"id": 1, "sugar": 1, "spice": 2, "sugarMetabolism": 1, "spiceMetabolism": 1},
            "candidates": [
                {"candidate": 0, "x": 1, "y": 2, "sugar": 2, "spice": 1, "wealth": 3, "distance": 1},
                {"candidate": 1, "x": 2, "y": 2, "sugar": 1, "spice": 3, "wealth": 4, "distance": 2},
            ],
        }]
        with patch.object(client, "_request", return_value={"answers": {"agent_1": {"choice": "0"}}}) as request:
            result = client.choose_cells(faction_state)

        self.assertEqual(result, {"1": 0})
        question = request.call_args.args[1]["agent_1"]
        self.assertIn("strictly above 0", question["instructions"])
        self.assertIn("sugar 2 and spice 1 available for collection", question["criteria"]["0"])

    def test_tev1_client_choice_request(self):
        client = tev_client.TevClient()
        mock_response = MagicMock()
        mock_response.read.return_value = json.dumps({
            "answers": {"move": {"choice": "1"}}
        }).encode()
        mock_response.__enter__.return_value = mock_response

        with patch.object(tev_client.urllib.request, "urlopen", return_value=mock_response) as urlopen:
            result = client.choose_cell({"id": 0}, [{"x": 1}, {"x": 2}])

        self.assertEqual(result, 1)
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/v1/systemone")
        self.assertIsNone(request.get_header("Authorization"))
        body = json.loads(request.data.decode())
        self.assertEqual(body["model"], "tev1:4b")
        self.assertEqual(set(body), {"state", "model", "questions"})

    def test_kev_client_choice_request_without_api_key(self):
        with patch.dict(os.environ, {"KEV_API_KEY": ""}):
            client = kev_client.KevClient("http://127.0.0.1:8009/v1/systemone", "kev-latest", 10)
            mock_response = MagicMock()
            mock_response.read.return_value = json.dumps({
                "answers": {"move": {"choice": "1"}}
            }).encode()
            mock_response.__enter__.return_value = mock_response

            with patch.object(kev_client.urllib.request, "urlopen", return_value=mock_response) as urlopen:
                result = client.choose_cell({"id": 0}, [{"x": 1}, {"x": 2}])

        self.assertEqual(result, 1)
        request = urlopen.call_args.args[0]
        self.assertIsNone(request.get_header("Authorization"))
        body = json.loads(request.data.decode())
        self.assertEqual(body["model"], "kev-latest")

    def test_jev_client_choice_request(self):
        client = jev_client.JevClient(
            "https://api.typesafe.ai/v1/systemone", "jev-latest", 10, api_key="test-key"
        )
        mock_response = MagicMock()
        mock_response.read.return_value = json.dumps({
            "model": "jev-1.13.0",
            "answers": {
                "move": {
                    "type": "choice",
                    "choice": "1",
                    "confidence": 0.9,
                }
            },
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }).encode()
        mock_response.__enter__.return_value = mock_response

        with patch.object(jev_client.urllib.request, "urlopen", return_value=mock_response) as urlopen:
            result = client.choose_cell({"id": 0}, [{"x": 1}, {"x": 2}])

        self.assertEqual(result, 1)
        request = urlopen.call_args.args[0]
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
        body = json.loads(request.data.decode())
        self.assertEqual(body["model"], "jev-latest")
        self.assertEqual(set(body), {"state", "model", "questions"})

    def test_vllm_client_talk_success(self):
        client = vllm_client.VLLMClient("http://127.0.0.1:8000/v1", "test-model", 10)
        mock_response = {
            "dialogue": [
                {"speaker": 0, "message": "Hello from agent 0!"},
                {"speaker": 1, "message": "Greetings, agent 0!"}
            ]
        }
        with patch.object(client, "_request", return_value=mock_response):
            result = client.talk({"id": 0}, {"id": 1})
            self.assertEqual(len(result), 2)
            self.assertEqual(result[0]["speaker"], 0)
            self.assertEqual(result[0]["message"], "Hello from agent 0!")
            self.assertEqual(result[1]["speaker"], 1)

    def test_vllm_client_talk_alt_format(self):
        client = vllm_client.VLLMClient("http://127.0.0.1:8000/v1", "test-model", 10)
        mock_response = {
            "speaker_message": "Do you have sugar?",
            "listener_message": "Yes, I have 10 sugar."
        }
        with patch.object(client, "_request", return_value=mock_response):
            result = client.talk({"id": 0}, {"id": 1})
            self.assertEqual(len(result), 2)
            self.assertEqual(result[0]["speaker"], 0)
            self.assertEqual(result[0]["message"], "Do you have sugar?")
            self.assertEqual(result[1]["speaker"], 1)

    def test_vllm_client_talk_failure(self):
        client = vllm_client.VLLMClient("http://127.0.0.1:8000/v1", "test-model", 10)
        with patch.object(client, "_request", side_effect=urllib.error.URLError("Connection refused")):
            result = client.talk({"id": 0}, {"id": 1})
            self.assertIsNone(result)

    def test_ollama_client_talk_success(self):
        client = ollama_client.OllamaClient("http://127.0.0.1:11434", "test-model", 10)
        mock_response = {
            "dialogue": [
                {"speaker": 5, "message": "Nice weather on this cell."},
                {"speaker": 6, "message": "Indeed it is."}
            ]
        }
        with patch.object(client, "_request", return_value=mock_response):
            result = client.talk({"id": 5}, {"id": 6})
            self.assertEqual(len(result), 2)
            self.assertEqual(result[0]["speaker"], 5)

    def test_ollama_talk_prompt_explains_survival_and_grounding(self):
        client = ollama_client.OllamaClient("http://127.0.0.1:11434", "test-model", 10)
        states = {
            "id": 5,
            "sugar": 1,
            "spice": 2,
            "sugarMetabolism": 1,
            "spiceMetabolism": 1,
            "memory": [{"timestep": 1, "conversations": [{"dialogue": [{"message": "Let's forage together."}]}]}],
        }
        with patch.object(client, "_request", return_value={"dialogue": []}) as request:
            client.talk(states, {"id": 6, "sugar": 5, "spice": 3})

        prompt = request.call_args.args[0]
        self.assertIn("Let's forage together.", str(prompt["speaker"]["memory"]))
        instruction = request.call_args.args[0]["instruction"]
        self.assertIn("die if a resource is below", instruction)
        self.assertIn("sugarMetabolism sugar and spiceMetabolism spice", instruction)
        self.assertIn("Do not invent resources", instruction)
        self.assertIn("using the supplied IDs", instruction)

    def test_ollama_client_talk_parallel(self):
        client = ollama_client.OllamaClient("http://127.0.0.1:11434", "test-model", 10)
        mock_response = {"dialogue": [{"speaker": 0, "message": "Hi"}]}
        with patch.object(client, "_request", return_value=mock_response):
            pairs = [({"id": 0}, {"id": 1}), ({"id": 2}, {"id": 3})]
            results = client.talk_parallel(pairs)
            self.assertEqual(len(results), 2)
            self.assertEqual(results[0][0]["message"], "Hi")
            self.assertEqual(results[1][0]["message"], "Hi")

    def test_ollama_client_talk_failure(self):
        client = ollama_client.OllamaClient("http://127.0.0.1:11434", "test-model", 10)
        with patch.object(client, "_request", side_effect=TimeoutError("Timed out")):
            result = client.talk({"id": 0}, {"id": 1})
            self.assertIsNone(result)

    def test_gemini_client_talk_success(self):
        client = gemini_client.GeminiClient("https://endpoint", "model", 10, api_key="dummy")
        mock_response = {
            "dialogue": [
                {"speaker": 10, "message": "Greetings."},
                {"speaker": 20, "message": "Peace be with you."}
            ]
        }
        with patch.object(client, "_request", return_value=mock_response):
            result = client.talk({"id": 10}, {"id": 20})
            self.assertEqual(len(result), 2)
            self.assertEqual(result[0]["speaker"], 10)

    def test_gemini_client_talk_failure(self):
        client = gemini_client.GeminiClient("https://endpoint", "model", 10, api_key="dummy")
        with patch.object(client, "_request", side_effect=ValueError("Invalid API key")):
            result = client.talk({"id": 10}, {"id": 20})
            self.assertIsNone(result)


class TestAgentTalkIntegration(unittest.TestCase):
    def _create_test_sugarscape(self, simulationMode="llm", agentTalk=True):
        with open("config/llm.json") as f:
            data = json.load(f)
        config = data.get("sugarscapeOptions", data).copy()
        config["startingAgents"] = 0
        config["headlessMode"] = True
        config["logfile"] = None
        config["agentLogfile"] = None
        config["simulationMode"] = simulationMode
        config["agentTalk"] = agentTalk
        config["agentTalkMaxNeighbors"] = 1
        verified_config = sugarscape.verifyConfiguration(config)
        s = sugarscape.Sugarscape(verified_config)
        s.llmClient = MagicMock()
        return s

    def _create_agent_at(self, s, agent_id, x, y):
        if len(s.agentEndowments) == 0:
            s.agentEndowments = s.randomizeAgentEndowments(10)
        agent_config = s.agentEndowments[agent_id % len(s.agentEndowments)].copy()
        target_cell = s.environment.grid[x][y]
        a = agent.Agent(agent_id, 0, target_cell, agent_config)
        target_cell.agent = a
        s.agents.append(a)
        return a

    def test_agent_get_talk_state(self):
        s = self._create_test_sugarscape()
        a = self._create_agent_at(s, 1, 2, 3)
        a.memory = [{"timestep": 1, "conversations": [{"dialogue": [{"message": "Forage east."}]}]}]
        state = a.getTalkState()
        self.assertEqual(state["id"], 1)
        self.assertEqual(state["sugar"], a.sugar)
        self.assertEqual(state["x"], 2)
        self.assertEqual(state["y"], 3)
        self.assertEqual(state["memory"], a.memory)

    def test_agent_log_contains_conversation_for_both_agents(self):
        import csv
        import io

        s = self._create_test_sugarscape()
        speaker = self._create_agent_at(s, 1, 2, 2)
        listener = self._create_agent_at(s, 2, 2, 3)
        speaker.timestep = 1
        listener.timestep = 1
        listener.updateRuntimeStats()

        dialogue = [
            {"speaker": 1, "message": 'I have sugar, "maybe".'},
            {"speaker": 2, "message": "Let's forage together."},
        ]
        s.llmClient.talk.return_value = dialogue
        conversation = speaker.talk(listener)
        speaker.updateRuntimeStats()

        self.assertEqual(speaker.runtimeStats["conversations"], [conversation])
        self.assertEqual(listener.runtimeStats["conversations"], [conversation])

        s.agentLog = io.StringIO()
        s.logFormat = "csv"
        s.agentLogStarted = False
        s.startLog(s.agentLog)
        rows = list(csv.reader(io.StringIO(s.agentLog.getvalue())))
        headers = rows[0]
        conversationIndex = headers.index("conversations")
        for row in rows[1:]:
            self.assertEqual(len(row), len(headers))
            self.assertEqual(json.loads(row[conversationIndex]), [conversation])

    def test_talk_uses_paper_sized_message_area(self):
        s = self._create_test_sugarscape()
        speaker = self._create_agent_at(s, 1, 2, 2)
        self._create_agent_at(s, 2, 5, 5)
        self._create_agent_at(s, 3, 6, 2)
        s.configuration["agentTalkMaxNeighbors"] = 2
        s.llmClient.talk.return_value = [{"speaker": 1, "message": "Let's forage nearby."}]

        speaker.doTalk()

        self.assertEqual(s.llmClient.talk.call_count, 1)
        self.assertEqual(s.llmClient.talk.call_args_list[0].args[1]["id"], 2)

    def test_talk_range_wraps_across_torus_edges(self):
        s = self._create_test_sugarscape()
        speaker = self._create_agent_at(s, 1, 0, 0)
        self._create_agent_at(s, 2, s.environment.width - 1, s.environment.height - 1)
        s.llmClient.talk.return_value = [{"speaker": 1, "message": "Hello."}]

        speaker.doTalk()

        self.assertEqual(s.llmClient.talk.call_count, 1)

    def test_agent_talk_success(self):
        s = self._create_test_sugarscape()
        a1 = self._create_agent_at(s, 1, 2, 2)
        a2 = self._create_agent_at(s, 2, 2, 3) # adjacent neighbor

        mock_dialogue = [
            {"speaker": 1, "message": "Hello neighbor!"},
            {"speaker": 2, "message": "Good day to you."}
        ]
        s.llmClient.talk.return_value = mock_dialogue

        conv = a1.talk(a2)
        self.assertIsNotNone(conv)
        self.assertEqual(conv["speaker"], 1)
        self.assertEqual(conv["listener"], 2)
        self.assertEqual(conv["dialogue"], mock_dialogue)

        # Check recorded on both agents and sugarscape
        self.assertEqual(len(a1.conversations), 1)
        self.assertEqual(len(a2.conversations), 1)
        self.assertEqual(len(s.conversations), 1)
        self.assertEqual(a1.lastTalkPartners, 1)
        self.assertEqual(a2.lastTalkPartners, 1)

    def test_agent_talk_limits_each_message_length(self):
        s = self._create_test_sugarscape()
        a1 = self._create_agent_at(s, 1, 2, 2)
        a2 = self._create_agent_at(s, 2, 2, 3)
        s.configuration["agentTalkMaxLength"] = 250
        s.llmClient.talk.return_value = [
            {"speaker": 1, "message": "a" * 251},
            {"speaker": 2, "message": "あ" * 251},
        ]

        conversation = a1.talk(a2)

        self.assertEqual(len(conversation["dialogue"][0]["message"]), 250)
        self.assertEqual(len(conversation["dialogue"][1]["message"]), 250)
        self.assertEqual(s.llmClient.talk.call_args.args[0]["maxMessageLength"], 250)
        self.assertEqual(a2.conversations[0]["dialogue"][1]["message"], "あ" * 250)

    def test_agent_memory_keeps_recent_states_and_conversations(self):
        s = self._create_test_sugarscape()
        a1 = self._create_agent_at(s, 1, 2, 2)
        a2 = self._create_agent_at(s, 2, 2, 3)
        a1.timestep = 2
        s.llmClient.talk.return_value = [{"speaker": 1, "message": "Let's avoid competing for sugar."}]

        a1.talk(a2)
        a1.updateMemory()
        for timestep in (3, 4):
            a1.timestep = timestep
            a1.updateMemory()

        self.assertEqual([entry["timestep"] for entry in a1.getDecisionMemory()], [2, 3, 4])
        self.assertEqual(
            a1.getDecisionMemory()[0]["conversations"][0]["dialogue"][0]["message"],
            "Let's avoid competing for sugar."
        )

    def test_move_decision_receives_agent_memory(self):
        s = self._create_test_sugarscape()
        a1 = self._create_agent_at(s, 1, 2, 2)
        self._create_agent_at(s, 2, 2, 3)
        a1.memory = [{
            "timestep": 1,
            "state": {"x": 2, "y": 2, "sugar": 5, "spice": 3, "happiness": 0.5},
            "action": {"moveOptimal": True, "moveRank": 0},
            "conversations": [{"speaker": 1, "listener": 2, "dialogue": [{"speaker": 2, "message": "I will move east."}]}],
        }]
        s.llmClient = MagicMock(spec=["choose_cells"])
        s.llmClient.choose_cells.return_value = {"1": 0, "2": 0}

        a1.findBestCell()

        faction_states = [call.args[0] for call in s.llmClient.choose_cells.call_args_list]
        agent_state = next(record["agent"] for faction in faction_states for record in faction if record["agent"]["id"] == 1)
        self.assertEqual(agent_state["memory"], a1.getDecisionMemory())
        candidates = next(record["candidates"] for faction in faction_states for record in faction if record["agent"]["id"] == 1)
        self.assertTrue(all("sugar" in candidate and "spice" in candidate for candidate in candidates))

    def test_sugarscape_talk_helper(self):
        s = self._create_test_sugarscape()
        a1 = self._create_agent_at(s, 1, 2, 2)
        a2 = self._create_agent_at(s, 2, 2, 3)

        s.llmClient.talk.return_value = [{"speaker": 1, "message": "Hi"}]
        conv = s.talk(a1, a2)
        self.assertIsNotNone(conv)
        self.assertEqual(len(s.conversations), 1)

    def test_do_talk_timestep_execution(self):
        s = self._create_test_sugarscape(simulationMode="llm", agentTalk=True)
        a1 = self._create_agent_at(s, 1, 2, 2)
        a2 = self._create_agent_at(s, 2, 2, 3)
        a1.updateNeighbors()
        a2.updateNeighbors()

        mock_dialogue = [
            {"speaker": 1, "message": "Nice day!"},
            {"speaker": 2, "message": "Yes, plenty of sugar."}
        ]
        s.llmClient.talk.return_value = mock_dialogue

        # Run a1.doTalk()
        a1.doTalk()
        self.assertEqual(len(s.conversations), 1)
        self.assertIn((1, 2), s.timestepTalkPairs)

        # Running a2.doTalk() in the same timestep should NOT duplicate conversation with a1
        a2.doTalk()
        self.assertEqual(len(s.conversations), 1)

    def test_do_talk_disabled_in_normal_mode(self):
        s = self._create_test_sugarscape(simulationMode="normal", agentTalk=False)
        a1 = self._create_agent_at(s, 1, 2, 2)
        a2 = self._create_agent_at(s, 2, 2, 3)
        a1.updateNeighbors()
        a2.updateNeighbors()

        a1.doTalk()
        self.assertEqual(len(s.conversations), 0)

    def test_do_talk_disabled_by_config(self):
        s = self._create_test_sugarscape(simulationMode="llm", agentTalk=False)
        a1 = self._create_agent_at(s, 1, 2, 2)
        a2 = self._create_agent_at(s, 2, 2, 3)
        a1.updateNeighbors()
        a2.updateNeighbors()

    def test_debug_mode_talk_prints(self):
        import io
        s = self._create_test_sugarscape(simulationMode="llm", agentTalk=True)
        s.debug = ["talk"]
        a1 = self._create_agent_at(s, 1, 2, 2)
        a2 = self._create_agent_at(s, 2, 2, 3)
        a1.debug = ["talk"]
        a2.debug = ["talk"]

        mock_dialogue = [
            {"speaker": 1, "message": "Can I trade with you?"},
            {"speaker": 2, "message": "Sure, what do you need?"}
        ]
        s.llmClient.talk.return_value = mock_dialogue

        captured = io.StringIO()
        with patch('sys.stdout', captured):
            a1.talk(a2)
        output = captured.getvalue()
        self.assertIn("Agent 1 talked with Agent 2", output)
        self.assertIn("Can I trade with you?", output)
        self.assertIn("Sure, what do you need?", output)


if __name__ == "__main__":
    unittest.main()
