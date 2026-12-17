"""LLM-driven survival simulation (Sugarscape-style, spec v2)."""

from .config import SurvivalConfig, config_from_dict, load_config
from .engine import SurvivalEngine
from .model import Agent, Decision, Event, MemoryEntry

__all__ = [
    "SurvivalConfig",
    "config_from_dict",
    "load_config",
    "SurvivalEngine",
    "Agent",
    "Decision",
    "Event",
    "MemoryEntry",
]
