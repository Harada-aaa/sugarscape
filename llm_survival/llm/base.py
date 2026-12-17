"""LLM client protocol and deterministic test clients."""

from __future__ import annotations

import json
import re
import threading
import time
from collections import defaultdict, deque
from typing import Callable, Protocol


def call_with_retries(func: Callable[[], str], retries: int) -> str:
    """Call ``func`` up to ``retries + 1`` times with a short backoff."""
    retries = max(0, int(retries))
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            return func()
        except Exception as error:  # noqa: BLE001 - the caller decides the fallback.
            last_error = error
            if attempt >= retries:
                break
            time.sleep(min(2.0, 0.25 * (attempt + 1)))
    if last_error is None:
        raise RuntimeError("retry helper called without an error")
    raise last_error


class LLMClient(Protocol):
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Return the assistant's response text for one chat completion."""


class MockClient:
    """Deterministic client used by tests and dry runs."""

    def __init__(self, responses: list[str] | Callable[[str, str], str] | str):
        self._lock = threading.Lock()
        self._index = 0
        self._responses = responses
        self.calls: list[tuple[str, str]] = []

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        with self._lock:
            self.calls.append((system_prompt, user_prompt))
            if callable(self._responses):
                return self._responses(system_prompt, user_prompt)
            if isinstance(self._responses, str):
                return self._responses
            if not self._responses:
                raise RuntimeError("MockClient has no responses configured")
            if self._index >= len(self._responses):
                return self._responses[-1]
            response = self._responses[self._index]
            self._index += 1
            return response


_NAME_RE = re.compile(r"(?m)^[ \t]*Name:[ \t]*(.+?)[ \t]*$")
_ENERGY_ENTRY_RE = re.compile(r"(?m)^[ \t]*E=\((-?\d+),(-?\d+)\)[ \t]*$")
_TREASURE_ENTRY_RE = re.compile(r"(?m)^[ \t]*T=\((-?\d+),(-?\d+)\)[ \t]*$")


class HeuristicMockClient:
    """A deterministic mock that walks toward visible energy or treasure.

    This is a dry-run/demo client: it lets the GUI show real movement without
    requiring an API endpoint. It is intentionally simple and is not a model of
    intelligent foraging.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts: defaultdict[str, int] = defaultdict(int)
        self.calls: list[tuple[str, str]] = []

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        with self._lock:
            self.calls.append((system_prompt, user_prompt))
            name_match = _NAME_RE.search(user_prompt)
            name = name_match.group(1) if name_match else f"agent-{len(self.calls)}"
            counter = self._counts[name]
            self._counts[name] += 1

        action, target = self._choose_action(user_prompt, name, counter)
        if action == "stay":
            summary = f"I will stay here to collect the {target}."
            memory = f"I stayed to collect the {target}."
        elif target == "explore":
            summary = "I will explore the grid to find energy sources."
            memory = f"I moved {action} to explore."
        else:
            summary = f"I will move {action} toward the nearest {target}."
            memory = f"I moved {action} toward the nearest {target}."

        return (
            f"Summary: {summary}\n"
            "Thoughts: Moving should help me survive and find resources.\n"
            f"Next Action: {action}\n"
            "Share: none\n"
            "Attack: none\n"
            "Message: none\n"
            f"Memory: {memory}\n"
        )

    @classmethod
    def _choose_action(cls, prompt: str, name: str, counter: int) -> tuple[str, str]:
        energy = cls._nearest(prompt, _ENERGY_ENTRY_RE)
        if energy is not None:
            return cls._direction(*energy), "energy source"
        treasure = cls._nearest(prompt, _TREASURE_ENTRY_RE)
        if treasure is not None:
            return cls._direction(*treasure), "treasure"
        directions = ("y-1", "x+1", "y+1", "x-1")
        checksum = sum(ord(character) for character in name) + counter
        return directions[checksum % len(directions)], "explore"

    @staticmethod
    def _nearest(prompt: str, pattern: re.Pattern[str]) -> tuple[int, int] | None:
        best: tuple[int, int] | None = None
        best_distance: int | None = None
        for match in pattern.finditer(prompt):
            dx, dy = int(match.group(1)), int(match.group(2))
            distance = abs(dx) + abs(dy)
            if best_distance is None or distance < best_distance:
                best = (dx, dy)
                best_distance = distance
        return best

    @staticmethod
    def _direction(dx: int, dy: int) -> str:
        if dx == 0 and dy == 0:
            return "stay"
        if abs(dx) >= abs(dy):
            return "x+1" if dx > 0 else "x-1"
        return "y+1" if dy > 0 else "y-1"


class ReplayClient:
    """Replay responses from a previous JSONL log, keyed by step and agent."""

    def __init__(self, log_path: str):
        self._responses: dict[tuple[int, str], deque[str]] = defaultdict(deque)
        self._context = threading.local()
        with open(log_path, encoding="utf-8") as log_file:
            content = log_file.read()

        if content.lstrip().startswith("["):
            records = json.loads(content)
        else:
            records = []
            for line in content.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

        for record in records:
            if not isinstance(record, dict) or record.get("type") != "llm":
                continue
            key = (int(record["step"]), str(record["agent"]))
            self._responses[key].append(record.get("response", ""))

    def set_context(self, step: int, agent_name: str) -> None:
        self._context.value = (step, agent_name)

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        context = getattr(self._context, "value", None)
        if context is None:
            raise RuntimeError("ReplayClient.set_context must be called before complete")
        queue = self._responses.get(context)
        if not queue:
            raise RuntimeError(f"no replayed response for {context}")
        return queue.popleft()
