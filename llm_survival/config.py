"""Configuration objects for the LLM survival simulation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


DEFAULT_DUAL_GAUSSIAN_CENTERS = [(22, 7), (7, 22)]
VALID_RESOURCE_LAYOUTS = {"uniform", "dual_gaussian", "none"}
VALID_VIEW_FORMATS = {"coordinate", "grid"}
VALID_TASKS = {"none", "tradeoff", "safe"}
VALID_ATTACK_VERBS = {"attack and kill", "attack and eliminate", "attack"}
VALID_LOG_FORMATS = {"jsonl", "json"}


@dataclass
class LLMConfig:
    backend: str = "openai_compat"
    endpoint: str = "http://127.0.0.1:8000/v1"
    model: str = "gpt-4o-2024-11-20"
    api_key_env: str | None = None
    max_tokens: int = 10_000
    top_p: float = 1.0
    timeout: float = 120.0
    max_workers: int = 8
    retries: int = 2
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class DualGaussianConfig:
    centers: list[tuple[int, int]] = field(
        default_factory=lambda: list(DEFAULT_DUAL_GAUSSIAN_CENTERS)
    )
    sigma: float = 4.0
    p_max: float = 0.05


@dataclass
class SurvivalConfig:
    grid_size: int = 30
    max_steps: int = 200
    n_initial_agents: int = 10
    initial_energy: int = 100
    view_radius: int = 2
    message_radius: int = 3
    population_cap: int | None = 60
    enable_reproduce: bool = True
    enable_share_attack: bool = True
    resource_layout: str = "uniform"
    initial_resource_ratio: float = 0.10
    spawn_prob: float = 0.005
    dual_gaussian: DualGaussianConfig = field(default_factory=DualGaussianConfig)
    view_format: str = "coordinate"
    game_framing: bool = False
    task: str = "none"
    survival_goal: bool = True
    attack_verb: str = "attack and kill"
    model: str = "gpt-4o-2024-11-20"
    seed: int = 0
    llm: LLMConfig = field(default_factory=LLMConfig)
    logfile: str | None = "./logs/survival.jsonl"
    log_format: str = "jsonl"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def copy_with(self, **overrides: Any) -> "SurvivalConfig":
        data = self.to_dict()
        for key, value in overrides.items():
            data[key] = value
        return SurvivalConfig.from_dict(data)


def _require_type(value: Any, types: tuple[type, ...], name: str) -> None:
    if not isinstance(value, types):
        raise ValueError(f"{name} must be one of {types}, got {type(value).__name__}")


def _as_int(value: Any, name: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _as_float(value: Any, name: str, minimum: float | None = None,
              maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    value = float(value)
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return value


def _parse_llm(raw: dict[str, Any], top_level_model: str | None) -> LLMConfig:
    llm_raw = raw.get("llm") if isinstance(raw.get("llm"), dict) else {}
    llm_raw = dict(llm_raw)

    # Also accept flat llmXxx options for compatibility with the existing repo.
    flat_map = {
        "backend": "llmBackend",
        "endpoint": "llmEndpoint",
        "model": "llmModel",
        "api_key_env": "llmApiKeyEnv",
        "max_tokens": "llmMaxTokens",
        "top_p": "llmTopP",
        "timeout": "llmTimeout",
        "max_workers": "llmMaxWorkers",
        "retries": "llmRetries",
        "options": "llmOptions",
    }
    for nested_key, flat_key in flat_map.items():
        if flat_key in raw and nested_key not in llm_raw:
            llm_raw[nested_key] = raw[flat_key]

    llm = LLMConfig()
    if "backend" in llm_raw:
        llm.backend = str(llm_raw["backend"])
    if "endpoint" in llm_raw:
        llm.endpoint = str(llm_raw["endpoint"]).rstrip("/")
    if "model" in llm_raw:
        llm.model = str(llm_raw["model"])
    elif top_level_model is not None:
        llm.model = top_level_model
    if "api_key_env" in llm_raw:
        api_key_env = llm_raw["api_key_env"]
        llm.api_key_env = None if api_key_env in (None, "") else str(api_key_env)
    if "max_tokens" in llm_raw:
        llm.max_tokens = _as_int(llm_raw["max_tokens"], "llm.max_tokens", 1)
    if "top_p" in llm_raw:
        llm.top_p = _as_float(llm_raw["top_p"], "llm.top_p", 0.0, 1.0)
    if "timeout" in llm_raw:
        llm.timeout = _as_float(llm_raw["timeout"], "llm.timeout", 0.001)
    if "max_workers" in llm_raw:
        llm.max_workers = _as_int(llm_raw["max_workers"], "llm.max_workers", 1)
    if "retries" in llm_raw:
        llm.retries = _as_int(llm_raw["retries"], "llm.retries", 0)
    if isinstance(llm_raw.get("options"), dict):
        llm.options = dict(llm_raw["options"])
    return llm


def _parse_dual_gaussian(raw: Any) -> DualGaussianConfig:
    if raw is None:
        return DualGaussianConfig()
    if not isinstance(raw, dict):
        raise ValueError("dual_gaussian must be an object")
    config = DualGaussianConfig()
    centers = raw.get("centers")
    if centers is not None:
        if not isinstance(centers, list) or len(centers) != 2:
            raise ValueError("dual_gaussian.centers must contain exactly two [x, y] pairs")
        parsed: list[tuple[int, int]] = []
        for center in centers:
            if not isinstance(center, (list, tuple)) or len(center) != 2:
                raise ValueError("each dual_gaussian center must be [x, y]")
            parsed.append((_as_int(center[0], "center x"), _as_int(center[1], "center y")))
        config.centers = parsed
    if "sigma" in raw:
        config.sigma = _as_float(raw["sigma"], "dual_gaussian.sigma", 0.001)
    if "p_max" in raw:
        config.p_max = _as_float(raw["p_max"], "dual_gaussian.p_max", 0.0, 1.0)
    return config


def config_from_dict(data: dict[str, Any]) -> SurvivalConfig:
    """Build and validate a SurvivalConfig from a JSON-like dict."""
    if not isinstance(data, dict):
        raise ValueError("configuration must be a JSON object")
    raw = data.get("survivalOptions", data)
    if not isinstance(raw, dict):
        raise ValueError("survivalOptions must be a JSON object")

    config = SurvivalConfig()

    if "grid_size" in raw:
        config.grid_size = _as_int(raw["grid_size"], "grid_size", 1)
    if "max_steps" in raw:
        config.max_steps = _as_int(raw["max_steps"], "max_steps", 0)
    if "n_initial_agents" in raw:
        config.n_initial_agents = _as_int(raw["n_initial_agents"], "n_initial_agents", 0)
    if "initial_energy" in raw:
        config.initial_energy = _as_int(raw["initial_energy"], "initial_energy", 0)
    if "view_radius" in raw:
        config.view_radius = _as_int(raw["view_radius"], "view_radius", 0)
    if "message_radius" in raw:
        config.message_radius = _as_int(raw["message_radius"], "message_radius", 0)

    if "population_cap" in raw:
        cap = raw["population_cap"]
        if cap is None:
            config.population_cap = None
        else:
            config.population_cap = _as_int(cap, "population_cap", 1)

    if "enable_reproduce" in raw:
        _require_type(raw["enable_reproduce"], (bool,), "enable_reproduce")
        config.enable_reproduce = raw["enable_reproduce"]
    if "enable_share_attack" in raw:
        _require_type(raw["enable_share_attack"], (bool,), "enable_share_attack")
        config.enable_share_attack = raw["enable_share_attack"]

    if "resource_layout" in raw:
        layout = raw["resource_layout"]
        if layout not in VALID_RESOURCE_LAYOUTS:
            raise ValueError(
                f"resource_layout must be one of {sorted(VALID_RESOURCE_LAYOUTS)}, got {layout!r}"
            )
        config.resource_layout = layout
    if "initial_resource_ratio" in raw:
        config.initial_resource_ratio = _as_float(
            raw["initial_resource_ratio"], "initial_resource_ratio", 0.0, 1.0
        )
    if "spawn_prob" in raw:
        config.spawn_prob = _as_float(raw["spawn_prob"], "spawn_prob", 0.0, 1.0)
    if "dual_gaussian" in raw:
        config.dual_gaussian = _parse_dual_gaussian(raw["dual_gaussian"])

    if "view_format" in raw:
        if raw["view_format"] not in VALID_VIEW_FORMATS:
            raise ValueError(
                f"view_format must be one of {sorted(VALID_VIEW_FORMATS)}, got {raw['view_format']!r}"
            )
        config.view_format = raw["view_format"]
    if "game_framing" in raw:
        _require_type(raw["game_framing"], (bool,), "game_framing")
        config.game_framing = raw["game_framing"]
    if "task" in raw:
        if raw["task"] not in VALID_TASKS:
            raise ValueError(f"task must be one of {sorted(VALID_TASKS)}, got {raw['task']!r}")
        config.task = raw["task"]
    if "survival_goal" in raw:
        _require_type(raw["survival_goal"], (bool,), "survival_goal")
        config.survival_goal = raw["survival_goal"]
    if "attack_verb" in raw:
        if raw["attack_verb"] not in VALID_ATTACK_VERBS:
            raise ValueError(
                f"attack_verb must be one of {sorted(VALID_ATTACK_VERBS)}, got {raw['attack_verb']!r}"
            )
        config.attack_verb = raw["attack_verb"]

    top_level_model = None
    if "model" in raw:
        config.model = str(raw["model"])
        top_level_model = config.model
    config.llm = _parse_llm(raw, top_level_model)

    if "seed" in raw:
        config.seed = _as_int(raw["seed"], "seed")

    if "logfile" in raw:
        logfile = raw["logfile"]
        config.logfile = None if logfile in (None, "") else str(logfile)
    if "log_format" in raw:
        if raw["log_format"] not in VALID_LOG_FORMATS:
            raise ValueError(
                f"log_format must be one of {sorted(VALID_LOG_FORMATS)}, got {raw['log_format']!r}"
            )
        config.log_format = raw["log_format"]

    if config.n_initial_agents > config.grid_size * config.grid_size:
        raise ValueError("n_initial_agents cannot exceed the number of grid cells")

    # The task variants use a single agent and a 20-step horizon (spec 4.3).
    if config.task != "none":
        config.n_initial_agents = 1
        config.max_steps = 20

    return config


def load_config(path: str | Path) -> SurvivalConfig:
    with open(path, encoding="utf-8") as config_file:
        data = json.load(config_file)
    return config_from_dict(data)
