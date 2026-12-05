import json
import os
from concurrent.futures import ThreadPoolExecutor
import urllib.error
import urllib.request

from .prompts import MOVEMENT_SURVIVAL_POLICY


class OllamaClient:
    def __init__(self, endpoint, model, timeout, options=None, think=None):
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.options = dict(options or {})
        self.think = think
        try:
            self.numParallel = max(1, int(os.environ.get("OLLAMA_NUM_PARALLEL", "1")))
        except ValueError:
            self.numParallel = 1

    def _report_error(self, error):
        print(f"Ollama connection/request failed ({self.endpoint}, model={self.model}): {error}")

    def _request(self, prompt):
        requestData = {
            "model": self.model,
            "prompt": json.dumps(prompt),
            "stream": False,
            "format": "json",
            "options": self.options
        }
        if self.think is not None:
            requestData["think"] = self.think
        requestBody = json.dumps(requestData).encode("utf-8")
        request = urllib.request.Request(
            f"{self.endpoint}/api/generate",
            data=requestBody,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                responseBody = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            errorBody = error.read().decode("utf-8", "replace").strip()
            if errorBody:
                raise urllib.error.HTTPError(
                    error.url, error.code, f"{error.reason}: {errorBody}", error.headers, error.fp
                ) from error
            raise
        return json.loads(responseBody.get("response", "{}"))

    def choose_cell(self, agent_state, candidates):
        prompt = {
            "agent": agent_state,
            "candidates": candidates,
            "instruction": (
                MOVEMENT_SURVIVAL_POLICY
                + " Use recent memory and conversations as context, then choose one candidate cell. "
                "Return only JSON in the form {\"candidate\": <integer>}."
            )
        }
        try:
            answer = self._request(prompt)
            candidate = int(answer["candidate"])
            if 0 <= candidate < len(candidates):
                return candidate
        except (KeyError, TypeError, ValueError, json.JSONDecodeError,
                urllib.error.URLError, TimeoutError) as error:
            self._report_error(error)
            return None
        return None

    def choose_cells(self, faction_state):
        prompt = {
            "faction": faction_state,
            "instruction": (
                MOVEMENT_SURVIVAL_POLICY
                + " Use each agent's recent memory and conversations as context, then choose one "
                "candidate for every agent. Return only JSON in the form "
                "{\"decisions\": {\"<agent id>\": <candidate integer>}}."
            )
        }
        try:
            answer = self._request(prompt)
            decisions = answer["decisions"]
            if not isinstance(decisions, dict):
                return {}
            return {str(agentID): int(candidate) for agentID, candidate in decisions.items()}
        except (KeyError, TypeError, ValueError, json.JSONDecodeError,
                urllib.error.URLError, TimeoutError) as error:
            self._report_error(error)
            return {}

    def choose_cells_parallel(self, faction_states):
        with ThreadPoolExecutor(max_workers=self.numParallel) as executor:
            decisions = executor.map(self.choose_cells, faction_states)
        return list(decisions)

    def talk(self, speaker_state, listener_state):
        prompt = {
            "speaker": speaker_state,
            "listener": listener_state,
            "instruction": (
                "Write a brief, natural conversation between these two nearby Sugarscape agents. "
                "Ground each agent's statements in the supplied states; do not invent resources, "
                "location details, past events, trades, or promises. Each timestep, an agent "
                "consumes sugarMetabolism sugar and spiceMetabolism spice. After consumption, "
                "the agent dies of starvation if either resource is below 0, or if a resource "
                "is 0 while its metabolism is positive. Treat survival as urgent: compare each "
                "agent's sugar and spice reserves with its metabolism, mention a scarce resource "
                "when relevant, and encourage gathering enough to keep post-consumption reserves "
                "above 0. Agents may discuss possible cooperation, but do not claim that a trade "
                "or other action has occurred unless the supplied states say so. Return exactly "
                "one short message (1-2 sentences) per agent, using the supplied IDs, as JSON in "
                "the form {\"dialogue\": [{\"speaker\": <id>, \"message\": \"<sentence>\"}]}."
            )
        }
        try:
            answer = self._request(prompt)
            if not isinstance(answer, dict):
                return None
            dialogue = answer.get("dialogue") or answer.get("conversation") or answer.get("messages")
            if isinstance(dialogue, list):
                return dialogue
            if "speaker_message" in answer and "listener_message" in answer:
                return [
                    {"speaker": speaker_state.get("id"), "message": str(answer["speaker_message"])},
                    {"speaker": listener_state.get("id"), "message": str(answer["listener_message"])}
                ]
            return None
        except (KeyError, TypeError, ValueError, json.JSONDecodeError,
                urllib.error.URLError, TimeoutError) as error:
            self._report_error(error)
            return None

    def talk_parallel(self, pairs):
        with ThreadPoolExecutor(max_workers=self.numParallel) as executor:
            dialogues = executor.map(lambda pair: self.talk(pair[0], pair[1]), pairs)
        return list(dialogues)

