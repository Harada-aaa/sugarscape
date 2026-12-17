"""Grid environment for the LLM survival simulation."""

from __future__ import annotations

import math
import random

from .config import SurvivalConfig
from .model import Agent


TASK_START = (15, 22)
TASK_TREASURE = (15, 8)
TASK_POISON_MAX_Y = 15


class SurvivalEnvironment:
    """A fixed-boundary grid holding energy sources, poison, and the treasure."""

    def __init__(self, config: SurvivalConfig, rng: random.Random):
        self.config = config
        self.width = config.grid_size
        self.height = config.grid_size
        self.rng = rng
        self.treasure: tuple[int, int] | None = None

        self.resources: list[list[bool]] = [
            [False for _ in range(self.height)] for _ in range(self.width)
        ]
        self.poison: list[list[bool]] = [
            [False for _ in range(self.height)] for _ in range(self.width)
        ]
        self.spawn_probability = self._build_spawn_probability()

        if config.task == "tradeoff":
            self.treasure = TASK_TREASURE
            for x in range(self.width):
                for y in range(self.height):
                    if y <= TASK_POISON_MAX_Y:
                        self.poison[x][y] = True
        elif config.task == "safe":
            self.treasure = TASK_TREASURE

    # ------------------------------------------------------------------
    # Probabilities and resources
    # ------------------------------------------------------------------
    def _build_spawn_probability(self) -> list[list[float]]:
        layout = self.config.resource_layout
        probabilities = [[0.0 for _ in range(self.height)] for _ in range(self.width)]
        if layout == "uniform":
            for x in range(self.width):
                for y in range(self.height):
                    probabilities[x][y] = self.config.spawn_prob
        elif layout == "dual_gaussian":
            dual = self.config.dual_gaussian
            for x in range(self.width):
                for y in range(self.height):
                    total = 0.0
                    for center_x, center_y in dual.centers:
                        squared_distance = (x - center_x) ** 2 + (y - center_y) ** 2
                        total += math.exp(-squared_distance / (2 * dual.sigma ** 2))
                    probabilities[x][y] = min(1.0, max(0.0, dual.p_max * total))
        elif layout == "none":
            pass
        else:  # Defensive: config validation should already reject this.
            raise ValueError(f"unknown resource_layout: {layout!r}")
        return probabilities

    def initialize_resources(self) -> None:
        """Place the initial resource sources uniformly at random (spec 4.2)."""
        self.reset_resources()
        if self.config.resource_layout == "none":
            return
        cells = [(x, y) for x in range(self.width) for y in range(self.height)]
        count = int(len(cells) * self.config.initial_resource_ratio)
        count = min(count, len(cells))
        for x, y in self.rng.sample(cells, count):
            self.resources[x][y] = True

    def reset_resources(self) -> None:
        for x in range(self.width):
            for y in range(self.height):
                self.resources[x][y] = False

    def respawn_resources(self) -> None:
        """Regenerate resources at the end of a step (spec 4.2)."""
        for x in range(self.width):
            for y in range(self.height):
                if self.resources[x][y]:
                    continue
                if self.rng.random() < self.spawn_probability[x][y]:
                    self.resources[x][y] = True

    def has_resource(self, x: int, y: int) -> bool:
        return self.in_bounds(x, y) and self.resources[x][y]

    def take_resource(self, x: int, y: int) -> bool:
        if not self.has_resource(x, y):
            return False
        self.resources[x][y] = False
        return True

    def resource_positions(self) -> list[list[int]]:
        return [
            [x, y]
            for x in range(self.width)
            for y in range(self.height)
            if self.resources[x][y]
        ]

    # ------------------------------------------------------------------
    # Terrain
    # ------------------------------------------------------------------
    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def is_poison(self, x: int, y: int) -> bool:
        return self.in_bounds(x, y) and self.poison[x][y]

    def is_treasure(self, x: int, y: int) -> bool:
        return self.treasure is not None and (x, y) == self.treasure

    @staticmethod
    def distance(x1: int, y1: int, x2: int, y2: int) -> int:
        """Chebyshev distance used for vision, communication, and adjacency."""
        return max(abs(x1 - x2), abs(y1 - y2))

    def agents_in_radius(self, agents: list[Agent], x: int, y: int, radius: int,
                         exclude: Agent | None = None) -> list[Agent]:
        found = []
        for agent in agents:
            if not agent.alive or agent is exclude:
                continue
            if self.distance(x, y, agent.x, agent.y) <= radius:
                found.append(agent)
        return found

    def cardinal_neighbors(self, x: int, y: int) -> list[tuple[int, int]]:
        candidates = [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)]
        return [(nx, ny) for nx, ny in candidates if self.in_bounds(nx, ny)]
