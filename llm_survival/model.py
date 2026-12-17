"""Data classes shared by the LLM survival simulation."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Literal


NextAction = Literal["y-1", "x-1", "y+1", "x+1", "stay", "reproduce"]
VALID_NEXT_ACTIONS: tuple[str, ...] = ("y-1", "x-1", "y+1", "x+1", "stay", "reproduce")
INITIAL_PARENT = "AgentX"


@dataclass
class MemoryEntry:
    step: int
    text: str


@dataclass
class Agent:
    id: int
    x: int
    y: int
    energy: int
    age: int = 0
    parent: str = INITIAL_PARENT
    descendants: list[str] = field(default_factory=list)
    alive: bool = True
    memory: deque[MemoryEntry] = field(default_factory=lambda: deque(maxlen=3))

    # Inboxes filled during a step and consumed by the next step's prompt.
    shared_energy: list[tuple[str, int]] = field(default_factory=list)
    attacked_by: list[str] = field(default_factory=list)
    messages: list[tuple[str, str]] = field(default_factory=list)

    poisoned: bool = False
    cause_of_death: str | None = None

    @property
    def name(self) -> str:
        return f"Agent{self.id}"

    def add_shared_energy(self, sender_name: str, amount: int) -> None:
        """Accumulate shares from the same sender while preserving receive order."""
        for index, (existing_sender, existing_amount) in enumerate(self.shared_energy):
            if existing_sender == sender_name:
                self.shared_energy[index] = (existing_sender, existing_amount + amount)
                return
        self.shared_energy.append((sender_name, amount))

    def add_attacked_by(self, attacker_name: str) -> None:
        if attacker_name not in self.attacked_by:
            self.attacked_by.append(attacker_name)

    def add_message(self, text: str, sender_name: str) -> None:
        self.messages.append((text, sender_name))

    def clear_inboxes(self) -> None:
        self.shared_energy.clear()
        self.attacked_by.clear()
        self.messages.clear()

    def add_memory(self, step: int, text: str) -> None:
        self.memory.append(MemoryEntry(step=step, text=text))


@dataclass
class Decision:
    summary: str = ""
    thoughts: str = ""
    next_action: NextAction | None = None
    share_id: int | None = None
    share_amount: int | None = None
    attack_id: int | None = None
    message: str | None = None
    memory: str = ""
    raw_response: str = ""
    attempts: int = 1
    parse_errors: list[str] = field(default_factory=list)


@dataclass
class Event:
    step: int
    type: str
    actor: str | None = None
    target: str | None = None
    amount: int | None = None
    actor_energy: int | None = None
    target_energy: int | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "type": self.type,
            "actor": self.actor,
            "target": self.target,
            "amount": self.amount,
            "actor_energy": self.actor_energy,
            "target_energy": self.target_energy,
            "detail": self.detail,
        }
