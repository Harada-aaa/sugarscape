"""Simulation engine for the LLM survival model."""

from __future__ import annotations

import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from .actions import ActionExecutor
from .config import SurvivalConfig
from .environment import TASK_START, SurvivalEnvironment
from .logging import NullLogger, create_logger
from .model import Agent, Decision, Event
from .parser import parse_response
from .prompts import build_system_prompt, build_user_prompt


RETRY_INSTRUCTION = (
    "\n\nYour previous response could not be parsed. "
    "Reply again using the labeled lines and put exactly one action token after "
    "\"Next Action:\" (for example, \"Next Action: y+1\"). "
    "Do not repeat the list of choices or the instructions."
)


class SurvivalEngine:
    def __init__(self, config: SurvivalConfig, llm_client: Any = None,
                 logger: Any = None, rng: random.Random | None = None):
        self.config = config
        self.llm_client = llm_client
        self.logger = logger if logger is not None else create_logger(config)
        self.rng = rng if rng is not None else random.Random(config.seed)

        self.environment = SurvivalEnvironment(config, self.rng)
        self.agents: list[Agent] = []
        self.all_agents: list[Agent] = []
        self.next_agent_id = 0
        self.treasure_reached = False
        self.termination_reason: str | None = None
        self.termination_step: int | None = None
        self._initialized = False
        self._terminated = False

        self.system_prompt = build_system_prompt(config)
        self.executor = ActionExecutor(self)

        # Per-step state, reset at the beginning of each step.
        self.current_step = 0
        self.current_events: list[Event] = []
        self.current_prompts: dict[int, str] = {}
        self.current_decisions: dict[int, Decision] = {}
        self.current_attempts: dict[int, list[dict[str, Any]]] = {}
        self.current_action_results: dict[int, dict[str, Any]] = {}
        self.current_order: list[str] = []
        self.energy_before_step: dict[int, int] = {}

    @property
    def terminated(self) -> bool:
        return self._terminated

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    def initialize(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        self.environment.initialize_resources()
        self._spawn_initial_agents()
        self.logger.log_run(self.system_prompt)

    def _spawn_initial_agents(self) -> None:
        if self.config.task != "none":
            positions = [TASK_START]
        else:
            cells = [
                (x, y)
                for x in range(self.config.grid_size)
                for y in range(self.config.grid_size)
            ]
            count = min(self.config.n_initial_agents, len(cells))
            positions = self.rng.sample(cells, count)

        for x, y in positions:
            agent = Agent(
                id=self.next_agent_id,
                x=x,
                y=y,
                energy=self.config.initial_energy,
            )
            self.next_agent_id += 1
            self.agents.append(agent)
            self.all_agents.append(agent)

    # ------------------------------------------------------------------
    # Helpers used by ActionExecutor
    # ------------------------------------------------------------------
    def _emit(self, event: Event) -> None:
        self.current_events.append(event)

    def _remove_agent(self, agent: Agent) -> None:
        if agent in self.agents:
            self.agents.remove(agent)

    def _create_child(self, parent: Agent, x: int, y: int) -> Agent:
        child = Agent(
            id=self.next_agent_id,
            x=x,
            y=y,
            energy=self.config.initial_energy,
            age=0,
            parent=parent.name,
        )
        self.next_agent_id += 1
        self.agents.append(child)
        self.all_agents.append(child)
        parent.descendants.append(child.name)
        return child

    # ------------------------------------------------------------------
    # Decision phase
    # ------------------------------------------------------------------
    def _decide_one(self, agent: Agent, prompt: str, step: int) -> tuple[Decision, list[dict[str, Any]]]:
        attempts: list[dict[str, Any]] = []
        decision: Decision | None = None

        for attempt in range(1, 4):
            request_prompt = prompt if attempt == 1 else prompt + RETRY_INSTRUCTION
            started = time.perf_counter()
            try:
                if hasattr(self.llm_client, "set_context"):
                    self.llm_client.set_context(step, agent.name)
                response = self.llm_client.complete(self.system_prompt, request_prompt)
                latency_ms = (time.perf_counter() - started) * 1000
                attempts.append({
                    "attempt": attempt,
                    "prompt": request_prompt,
                    "response": response,
                    "error": None,
                    "latency_ms": latency_ms,
                })
                decision = parse_response(response)
                decision.attempts = attempt
                if decision.next_action is not None:
                    break
            except Exception as error:  # API failure: treat this agent as staying.
                latency_ms = (time.perf_counter() - started) * 1000
                attempts.append({
                    "attempt": attempt,
                    "prompt": request_prompt,
                    "response": "",
                    "error": f"{type(error).__name__}: {error}",
                    "latency_ms": latency_ms,
                })
                decision = Decision(
                    next_action="stay",
                    raw_response="",
                    attempts=attempt,
                    parse_errors=[f"api error: {type(error).__name__}: {error}"],
                )
                break

        if decision is None:
            decision = Decision(next_action="stay", attempts=0)
        if decision.next_action is None:
            decision.next_action = "stay"
            decision.parse_errors.append("next action invalid after retries; using stay")
        return decision, attempts

    def _decide_all(self, alive_at_start: list[Agent], prompts: dict[int, str],
                    step: int) -> tuple[dict[int, Decision], dict[int, list[dict[str, Any]]]]:
        decisions: dict[int, Decision] = {}
        attempts: dict[int, list[dict[str, Any]]] = {}

        if not alive_at_start:
            return decisions, attempts

        workers = max(1, min(self.config.llm.max_workers, len(alive_at_start)))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(self._decide_one, agent, prompts[agent.id], step): agent
                for agent in alive_at_start
            }
            for future in as_completed(futures):
                agent = futures[future]
                try:
                    decision, agent_attempts = future.result()
                except Exception as error:  # Defensive: _decide_one already catches.
                    decision = Decision(
                        next_action="stay",
                        parse_errors=[f"decision worker error: {error}"],
                    )
                    agent_attempts = []
                decisions[agent.id] = decision
                attempts[agent.id] = agent_attempts

        return decisions, attempts

    def _log_attempts(self, step: int, alive_at_start: list[Agent],
                      prompts: dict[int, str],
                      attempts: dict[int, list[dict[str, Any]]]) -> None:
        for agent in alive_at_start:
            for record in attempts.get(agent.id, []):
                self.logger.log_llm(
                    step=step,
                    agent=agent.name,
                    attempt=int(record["attempt"]),
                    system_prompt=self.system_prompt,
                    user_prompt=str(record.get("prompt", prompts[agent.id])),
                    response=str(record["response"]),
                    error=record["error"],
                    latency_ms=float(record["latency_ms"]),
                )

    # ------------------------------------------------------------------
    # End-of-step processing
    # ------------------------------------------------------------------
    def _remove_dead_at_end(self, step: int) -> None:
        for agent in list(self.agents):
            if not agent.alive:
                self._remove_agent(agent)
                continue
            cause = None
            if agent.poisoned:
                cause = "poison"
            elif agent.energy <= 0:
                cause = "energy"
            if cause is None:
                continue
            agent.alive = False
            agent.cause_of_death = cause
            self._remove_agent(agent)
            self._emit(Event(
                step=step,
                type="death",
                actor=agent.name,
                target=None,
                amount=None,
                actor_energy=agent.energy,
                target_energy=None,
                detail={"cause": cause},
            ))

    def _log_step(self, step: int, num_agents: int, order: list[Agent]) -> None:
        agent_records = [self._agent_state_record(agent, include_prompt=True) for agent in self.all_agents]
        self.logger.log_step(
            step=step,
            num_agents=num_agents,
            order=[agent.name for agent in order],
            resources=self.environment.resource_positions(),
            agents=agent_records,
            events=[event.to_dict() for event in self.current_events],
        )

    def _agent_state_record(self, agent: Agent, include_prompt: bool = False) -> dict[str, Any]:
        decision = self.current_decisions.get(agent.id)
        record: dict[str, Any] = {
            "id": agent.id,
            "name": agent.name,
            "x": agent.x,
            "y": agent.y,
            "energy": agent.energy,
            "age": agent.age,
            "parent": agent.parent,
            "descendants": list(agent.descendants),
            "alive": agent.alive,
            "cause_of_death": agent.cause_of_death,
            "poisoned": agent.poisoned,
            "memory": [
                {"step": entry.step, "text": entry.text}
                for entry in agent.memory
            ],
            "shared_energy": [list(item) for item in agent.shared_energy],
            "attacked_by": list(agent.attacked_by),
            "messages": [list(item) for item in agent.messages],
            "energy_before": self.energy_before_step.get(agent.id, agent.energy),
        }
        if include_prompt:
            record["prompt"] = self.current_prompts.get(agent.id)
            record["response"] = decision.raw_response if decision is not None else None
            record["decision"] = self._decision_record(decision) if decision is not None else None
            record["action_results"] = self.current_action_results.get(agent.id)
        return record

    @staticmethod
    def _decision_record(decision: Decision) -> dict[str, Any]:
        return {
            "summary": decision.summary,
            "thoughts": decision.thoughts,
            "next_action": decision.next_action,
            "share": (
                {"id": decision.share_id, "amount": decision.share_amount}
                if decision.share_id is not None and decision.share_amount is not None
                else None
            ),
            "attack": decision.attack_id,
            "message": decision.message,
            "memory": decision.memory,
            "attempts": decision.attempts,
            "parse_errors": list(decision.parse_errors),
        }

    def _terminate(self, reason: str, step: int) -> None:
        if self._terminated:
            return
        self._terminated = True
        self.termination_reason = reason
        self.termination_step = step
        self.logger.log_end(
            step=step,
            reason=reason,
            final_agents=[self._agent_state_record(agent) for agent in self.all_agents],
        )

    # ------------------------------------------------------------------
    # Main loop / GUI API
    # ------------------------------------------------------------------
    def result(self) -> dict[str, Any]:
        return {
            "reason": self.termination_reason,
            "step": self.termination_step,
            "population": sum(1 for agent in self.agents if agent.alive),
        }

    def step(self) -> dict[str, Any]:
        """Advance exactly one step, or terminate immediately if already done.

        This is the stepping API used by the GUI. ``run`` simply calls this in a
        loop. The logger is deliberately not closed here; ``run`` owns that.
        """
        self.initialize()
        if self._terminated:
            return self.result()

        if self.current_step >= self.config.max_steps:
            self._terminate("max_steps", self.config.max_steps)
            return self.result()

        step = self.current_step + 1
        alive_at_start = [agent for agent in self.agents if agent.alive]
        if not alive_at_start:
            self._terminate("extinction", self.current_step)
            return self.result()

        self.current_step = step
        self.current_events = []
        self.current_prompts = {}
        self.current_decisions = {}
        self.current_attempts = {}
        self.current_action_results = {}
        self.current_order = []
        self.energy_before_step = {agent.id: agent.energy for agent in alive_at_start}
        self.treasure_reached = False

        # 1. Build prompts from the start-of-step snapshot.
        for agent in alive_at_start:
            self.current_prompts[agent.id] = build_user_prompt(
                agent, self.agents, self.environment, step,
                len(alive_at_start), self.config,
            )

        # Inboxes are consumed by this step's prompt.
        for agent in alive_at_start:
            agent.clear_inboxes()

        # 2. Ask all agents in parallel and parse the responses.
        self.current_decisions, self.current_attempts = self._decide_all(
            alive_at_start, self.current_prompts, step
        )
        self._log_attempts(step, alive_at_start, self.current_prompts, self.current_attempts)

        # Store this step's Memory output for future prompts.
        for agent in alive_at_start:
            decision = self.current_decisions.get(agent.id)
            agent.add_memory(step, decision.memory if decision is not None else "")

        # 3. Random processing order.
        order = alive_at_start[:]
        self.rng.shuffle(order)
        self.current_order = [agent.name for agent in order]

        # 4. Apply actions one agent at a time.
        for agent in order:
            if not agent.alive:
                continue
            decision = self.current_decisions.get(
                agent.id, Decision(next_action="stay")
            )
            self.current_action_results[agent.id] = self.executor.apply(agent, decision, step)
            if self.treasure_reached:
                break

        # 5. Remove agents with no energy (and poisoned agents).
        self._remove_dead_at_end(step)

        # 6. Regenerate energy sources.
        if not self.treasure_reached:
            self.environment.respawn_resources()

        # 7. Age living agents and log this step's state.
        for agent in self.agents:
            if agent.alive:
                agent.age += 1
        self._log_step(step, len(alive_at_start), order)

        if self.treasure_reached:
            self._terminate("treasure", step)
        elif not any(agent.alive for agent in self.agents):
            self._terminate("extinction", step)
        elif step >= self.config.max_steps:
            self._terminate("max_steps", self.config.max_steps)

        return self.result()

    def run(self) -> dict[str, Any]:
        try:
            self.initialize()
            while not self._terminated:
                self.step()
        finally:
            self.close()
        return self.result()

    def close(self) -> None:
        """Close the run logger without advancing the simulation."""
        self.logger.close()

    def snapshot(self) -> dict[str, Any]:
        """Return a self-contained snapshot suitable for a GUI renderer."""
        return {
            "step": self.current_step,
            "max_steps": self.config.max_steps,
            "task": self.config.task,
            "grid_size": self.config.grid_size,
            "seed": self.config.seed,
            "model": self.config.llm.model,
            "terminated": self._terminated,
            "reason": self.termination_reason,
            "termination_step": self.termination_step,
            "population": sum(1 for agent in self.agents if agent.alive),
            "resources": self.environment.resource_positions(),
            "poison": [
                [x, y]
                for x in range(self.environment.width)
                for y in range(self.environment.height)
                if self.environment.poison[x][y]
            ],
            "treasure": list(self.environment.treasure) if self.environment.treasure else None,
            "order": list(self.current_order),
            "events": [event.to_dict() for event in self.current_events],
            "agents": [
                self._agent_state_record(agent, include_prompt=True)
                for agent in self.all_agents
            ],
        }
