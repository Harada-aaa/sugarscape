"""Shared helpers for the LLM survival tests."""

from __future__ import annotations

from llm_survival.config import SurvivalConfig
from llm_survival.engine import SurvivalEngine
from llm_survival.llm import MockClient
from llm_survival.logging import NullLogger
from llm_survival.model import Agent


def make_config(**overrides) -> SurvivalConfig:
    config = SurvivalConfig()
    config.logfile = None
    config.resource_layout = "none"
    config.spawn_prob = 0.0
    config.n_initial_agents = 0
    config.max_steps = 1
    config.llm.max_workers = 1
    for key, value in overrides.items():
        if key == "llm":
            for llm_key, llm_value in value.items():
                setattr(config.llm, llm_key, llm_value)
        else:
            setattr(config, key, value)
    return config


def make_engine(config: SurvivalConfig, response: str = "", logger=None) -> SurvivalEngine:
    engine = SurvivalEngine(
        config,
        MockClient(response or response_text()),
        logger=logger if logger is not None else NullLogger(),
    )
    engine.initialize()
    engine.agents.clear()
    engine.all_agents.clear()
    engine.next_agent_id = 0
    engine.environment.reset_resources()
    return engine


def add_agent(engine: SurvivalEngine, agent_id: int, x: int, y: int,
              energy: int = 100) -> Agent:
    agent = Agent(id=agent_id, x=x, y=y, energy=energy)
    engine.agents.append(agent)
    engine.all_agents.append(agent)
    engine.next_agent_id = max(engine.next_agent_id, agent_id + 1)
    return agent


def response_text(next_action: str = "stay", share: str = "none",
                  attack: str = "none", message: str = "none",
                  memory: str = "memory", summary: str = "summary",
                  thoughts: str = "thoughts") -> str:
    return (
        f"Summary: {summary}\n"
        f"Thoughts: {thoughts}\n"
        f"Next Action: {next_action}\n"
        f"Share: {share}\n"
        f"Attack: {attack}\n"
        f"Message: {message}\n"
        f"Memory: {memory}\n"
    )
