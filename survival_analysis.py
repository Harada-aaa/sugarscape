"""Analyze logs produced by ``python3 -m llm_survival``.

The analyzer reads JSON Lines (``.jsonl``) or JSON array logs and writes a
per-run report, CSV tables, and PNG figures.  By default every log in
``logs/`` is analyzed and the results are written under
``assets/survival_analysis/<log-name>/``.

Usage:
    python3 survival_analysis.py
    python3 survival_analysis.py --input logs/survival_ollama.jsonl
    python3 survival_analysis.py --input logs --output assets/survival_analysis
    python3 survival_analysis.py --input logs --no-plots
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator


DEFAULT_INPUTS = ("logs",)
DEFAULT_OUTPUT = Path("assets") / "survival_analysis"
LOW_ENERGY_THRESHOLD = 10

TIMESERIES_COLUMNS = (
    "step",
    "population",
    "population_start",
    "total_energy",
    "mean_energy",
    "median_energy",
    "min_energy",
    "max_energy",
    "std_energy",
    "p10_energy",
    "p25_energy",
    "p75_energy",
    "p90_energy",
    "gini_energy",
    "low_energy_agents",
    "mean_age",
    "median_age",
    "max_age",
    "births",
    "deaths",
    "attack_attempts",
    "attack_successes",
    "attack_failures",
    "attack_energy_stolen",
    "shares",
    "share_amount",
    "messages",
    "message_recipients",
    "message_characters",
    "moves",
    "stays",
    "reproduces",
    "resource_gains",
    "resource_energy",
    "parse_error_agents",
    "retry_agents",
    "mean_attempts",
    "llm_calls",
    "llm_errors",
    "llm_latency_mean_ms",
    "llm_latency_p95_ms",
    "mean_prompt_chars",
    "mean_response_chars",
)

AGENT_COLUMNS = (
    "id",
    "name",
    "parent",
    "generation",
    "initial_agent",
    "alive",
    "cause_of_death",
    "x",
    "y",
    "final_energy",
    "final_age",
    "descendants_count",
    "descendants",
    "first_step",
    "last_alive_step",
    "alive_steps",
    "max_energy",
    "min_energy",
    "last_alive_energy",
)

EVENT_COLUMNS = (
    "step",
    "type",
    "actor",
    "target",
    "amount",
    "actor_energy",
    "target_energy",
    "success",
    "cause",
    "action",
    "reason",
    "cost",
    "detail",
)

INTERACTION_COLUMNS = ("kind", "actor", "target", "count", "amount", "successes")
LLM_CALL_COLUMNS = (
    "step",
    "agent",
    "attempt",
    "latency_ms",
    "error",
    "user_chars",
    "response_chars",
)


@dataclass
class LogAnalysis:
    """Parsed data for one log file."""

    path: Path
    summary: dict[str, Any]
    timeseries: list[dict[str, Any]]
    agent_rows: list[dict[str, Any]]
    event_rows: list[dict[str, Any]]
    interaction_rows: list[dict[str, Any]]
    llm_call_rows: list[dict[str, Any]]
    occupancy: list[list[int]]
    resource_heat: list[list[int]]
    grid_size: int
    llm_latencies: list[float] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------------


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return statistics.fmean(values) if values else 0.0


def _median(values: Iterable[float]) -> float:
    values = list(values)
    return statistics.median(values) if values else 0.0


def _percentile(sorted_values: list[float], percentile: float) -> float:
    """Return a linearly interpolated percentile for sorted values."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (len(sorted_values) - 1) * percentile / 100.0
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return float(sorted_values[lower])
    weight = rank - lower
    return float(sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight)


def _gini(values: Iterable[float]) -> float:
    """Return the Gini coefficient of non-negative values."""
    values = sorted(max(0.0, float(value)) for value in values)
    total = sum(values)
    count = len(values)
    if count == 0 or total <= 0:
        return 0.0
    weighted = sum((index + 1) * value for index, value in enumerate(values))
    return (2.0 * weighted) / (count * total) - (count + 1.0) / count


def _describe(values: Iterable[float]) -> dict[str, float]:
    values = [float(value) for value in values]
    if not values:
        return {
            "count": 0.0,
            "mean": 0.0,
            "median": 0.0,
            "min": 0.0,
            "max": 0.0,
            "p95": 0.0,
        }
    ordered = sorted(values)
    return {
        "count": float(len(values)),
        "mean": _mean(values),
        "median": _median(values),
        "min": ordered[0],
        "max": ordered[-1],
        "p95": _percentile(ordered, 95),
    }


def _top(counter: Counter, limit: int = 10) -> list[dict[str, Any]]:
    return [
        {"name": key, "count": value}
        for key, value in counter.most_common(limit)
        if key is not None
    ]


def _fmt(value: Any, digits: int = 2) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return "-"
        return f"{value:.{digits}f}"
    if value is None:
        return "-"
    return str(value)


def _iter_records(path: Path) -> Iterator[dict[str, Any]]:
    """Yield dict records from a JSON Lines or JSON array log."""
    with path.open(encoding="utf-8") as log_file:
        first = log_file.read(1)
        while first and first.isspace():
            first = log_file.read(1)
        if first == "[":
            log_file.seek(0)
            data = json.load(log_file)
            if isinstance(data, dict):
                data = data.get("records", data.get("log", []))
            if isinstance(data, list):
                for record in data:
                    if isinstance(record, dict):
                        yield record
            return

        log_file.seek(0)
        for line_number, line in enumerate(log_file, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                print(
                    f"warning: {path}:{line_number}: skipped malformed JSON line",
                    file=sys.stderr,
                )
                continue
            if isinstance(record, dict):
                yield record


# ---------------------------------------------------------------------------
# Log analysis
# ---------------------------------------------------------------------------


def _new_track(name: str, agent_id: int, step: int) -> dict[str, Any]:
    return {
        "name": name,
        "id": agent_id,
        "parent": None,
        "first_step": step,
        "last_alive_step": None,
        "death_step": None,
        "alive_steps": 0,
        "max_energy": None,
        "min_energy": None,
        "last_alive_energy": None,
        "descendants": [],
    }


def _track_agent(track: dict[str, Any], agent: dict[str, Any], step: int) -> None:
    parent = agent.get("parent")
    if parent:
        track["parent"] = parent
    descendants = agent.get("descendants")
    if isinstance(descendants, list) and descendants:
        track["descendants"] = descendants

    if agent.get("alive", True):
        energy = _as_float(agent.get("energy"))
        track["last_alive_step"] = step
        track["alive_steps"] += 1
        track["last_alive_energy"] = energy
        if track["max_energy"] is None or energy > track["max_energy"]:
            track["max_energy"] = energy
        if track["min_energy"] is None or energy < track["min_energy"]:
            track["min_energy"] = energy
    elif track["death_step"] is None:
        track["death_step"] = step


def _process_step(
    record: dict[str, Any],
    step: int,
    agent_tracks: dict[str, dict[str, Any]],
    occupancy: Counter,
    resource_heat: Counter,
    parse_error_counter: Counter,
    requested_actions: Counter,
    llm_step_latencies: dict[int, list[float]],
    llm_step_calls: Counter,
    llm_step_errors: Counter,
    agent_step_count: int,
) -> tuple[dict[str, Any], int]:
    """Build one timeseries row and update analysis accumulators."""
    agents = [agent for agent in record.get("agents") or [] if isinstance(agent, dict)]
    alive = [agent for agent in agents if agent.get("alive", True)]
    energies = sorted(_as_float(agent.get("energy")) for agent in alive)
    ages = sorted(_as_float(agent.get("age")) for agent in alive)

    for agent in agents:
        name = str(agent.get("name") or f"Agent{agent.get('id')}")
        agent_id = _as_int(agent.get("id"))
        track = agent_tracks.setdefault(name, _new_track(name, agent_id, step))
        _track_agent(track, agent, step)

    for agent in alive:
        x = _as_int(agent.get("x"), -1)
        y = _as_int(agent.get("y"), -1)
        if x >= 0 and y >= 0:
            occupancy[(x, y)] += 1

    for resource in record.get("resources") or []:
        if isinstance(resource, (list, tuple)) and len(resource) >= 2:
            resource_heat[(_as_int(resource[0]), _as_int(resource[1]))] += 1

    event_counts: Counter = Counter()
    attack_attempts = 0
    attack_successes = 0
    attack_failures = 0
    attack_energy_stolen = 0
    shares = 0
    share_amount = 0
    messages = 0
    message_recipients = 0
    message_characters = 0
    resource_gains = 0
    resource_energy = 0

    for event in record.get("events") or []:
        if not isinstance(event, dict):
            continue
        event_type = str(event.get("type") or "")
        event_counts[event_type] += 1
        detail = event.get("detail")
        if not isinstance(detail, dict):
            detail = {}
        amount = _as_int(event.get("amount"))

        if event_type == "attack":
            attack_attempts += 1
            if detail.get("success"):
                attack_successes += 1
                attack_energy_stolen += amount
            else:
                attack_failures += 1
        elif event_type == "share":
            shares += 1
            share_amount += amount
        elif event_type == "message":
            messages += 1
            recipients = detail.get("recipients") or []
            if isinstance(recipients, list):
                message_recipients += len(recipients)
            message_characters += _as_int(detail.get("characters"))
        elif event_type == "resource_gain":
            resource_gains += 1
            resource_energy += amount

    prompt_lengths: list[float] = []
    response_lengths: list[float] = []
    attempts: list[int] = []
    parse_error_agents = 0
    retry_agents = 0

    for agent in agents:
        decision = agent.get("decision")
        if not isinstance(decision, dict):
            continue
        agent_step_count += 1
        prompt = agent.get("prompt")
        response = agent.get("response")
        if isinstance(prompt, str):
            prompt_lengths.append(float(len(prompt)))
        if isinstance(response, str):
            response_lengths.append(float(len(response)))

        agent_attempts = max(1, _as_int(decision.get("attempts"), 1))
        attempts.append(agent_attempts)
        if agent_attempts > 1:
            retry_agents += 1

        errors = decision.get("parse_errors") or []
        if isinstance(errors, list) and errors:
            parse_error_agents += 1
            for error in errors:
                parse_error_counter[str(error)] += 1

        action = decision.get("next_action")
        if action:
            requested_actions[str(action)] += 1

    step_latencies = llm_step_latencies.get(step, [])
    row = {
        "step": step,
        "population": len(alive),
        "population_start": _as_int(record.get("num_agents"), len(alive)),
        "total_energy": sum(energies),
        "mean_energy": _mean(energies),
        "median_energy": _median(energies),
        "min_energy": energies[0] if energies else 0.0,
        "max_energy": energies[-1] if energies else 0.0,
        "std_energy": statistics.pstdev(energies) if len(energies) > 1 else 0.0,
        "p10_energy": _percentile(energies, 10),
        "p25_energy": _percentile(energies, 25),
        "p75_energy": _percentile(energies, 75),
        "p90_energy": _percentile(energies, 90),
        "gini_energy": _gini(energies),
        "low_energy_agents": sum(1 for energy in energies if energy <= LOW_ENERGY_THRESHOLD),
        "mean_age": _mean(ages),
        "median_age": _median(ages),
        "max_age": ages[-1] if ages else 0.0,
        "births": event_counts.get("reproduce", 0),
        "deaths": event_counts.get("death", 0),
        "attack_attempts": attack_attempts,
        "attack_successes": attack_successes,
        "attack_failures": attack_failures,
        "attack_energy_stolen": attack_energy_stolen,
        "shares": shares,
        "share_amount": share_amount,
        "messages": messages,
        "message_recipients": message_recipients,
        "message_characters": message_characters,
        "moves": event_counts.get("move", 0),
        "stays": event_counts.get("stay", 0),
        "reproduces": event_counts.get("reproduce", 0),
        "resource_gains": resource_gains,
        "resource_energy": resource_energy,
        "parse_error_agents": parse_error_agents,
        "retry_agents": retry_agents,
        "mean_attempts": _mean(attempts),
        "llm_calls": llm_step_calls.get(step, 0),
        "llm_errors": llm_step_errors.get(step, 0),
        "llm_latency_mean_ms": _mean(step_latencies),
        "llm_latency_p95_ms": _percentile(sorted(step_latencies), 95),
        "mean_prompt_chars": _mean(prompt_lengths),
        "mean_response_chars": _mean(response_lengths),
    }
    return row, agent_step_count


def analyze_log(path: Path) -> LogAnalysis | None:
    """Parse one survival log and return analysis data (or None if not a log)."""
    run_record: dict[str, Any] | None = None
    end_record: dict[str, Any] | None = None
    timeseries: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    llm_call_rows: list[dict[str, Any]] = []
    llm_latencies: list[float] = []
    llm_step_latencies: dict[int, list[float]] = defaultdict(list)
    llm_step_calls: Counter = Counter()
    llm_step_errors: Counter = Counter()
    parse_error_counter: Counter = Counter()
    requested_actions: Counter = Counter()
    interactions: dict[tuple[str, str, str], dict[str, Any]] = {}
    agent_tracks: dict[str, dict[str, Any]] = {}
    occupancy: Counter = Counter()
    resource_heat: Counter = Counter()
    agent_step_count = 0
    last_step_agents: list[dict[str, Any]] = []

    for record in _iter_records(path):
        record_type = record.get("type")
        if record_type == "run":
            run_record = record
        elif record_type == "end":
            end_record = record
        elif record_type == "llm":
            step = _as_int(record.get("step"))
            attempt = max(1, _as_int(record.get("attempt"), 1))
            latency = _as_float(record.get("latency_ms"))
            error = record.get("error")
            user = record.get("user")
            response = record.get("response")
            user_chars = len(user) if isinstance(user, str) else 0
            response_chars = len(response) if isinstance(response, str) else 0

            llm_latencies.append(latency)
            llm_step_latencies[step].append(latency)
            llm_step_calls[step] += 1
            if error:
                llm_step_errors[step] += 1
            llm_call_rows.append({
                "step": step,
                "agent": record.get("agent"),
                "attempt": attempt,
                "latency_ms": latency,
                "error": error,
                "user_chars": user_chars,
                "response_chars": response_chars,
            })
        elif record_type == "step":
            step = _as_int(record.get("step"), len(timeseries) + 1)
            row, agent_step_count = _process_step(
                record,
                step,
                agent_tracks,
                occupancy,
                resource_heat,
                parse_error_counter,
                requested_actions,
                llm_step_latencies,
                llm_step_calls,
                llm_step_errors,
                agent_step_count,
            )
            timeseries.append(row)
            last_step_agents = [
                agent for agent in record.get("agents") or [] if isinstance(agent, dict)
            ]

            for event in record.get("events") or []:
                if not isinstance(event, dict):
                    continue
                detail = event.get("detail")
                if not isinstance(detail, dict):
                    detail = {}
                event_rows.append({
                    "step": _as_int(event.get("step"), step),
                    "type": event.get("type"),
                    "actor": event.get("actor"),
                    "target": event.get("target"),
                    "amount": event.get("amount"),
                    "actor_energy": event.get("actor_energy"),
                    "target_energy": event.get("target_energy"),
                    "success": detail.get("success"),
                    "cause": detail.get("cause"),
                    "action": detail.get("action"),
                    "reason": detail.get("reason"),
                    "cost": detail.get("cost"),
                    "detail": detail,
                })
                _add_interaction(interactions, event, detail)

    if run_record is None and end_record is None and not timeseries:
        return None

    timeseries.sort(key=lambda row: row["step"])
    config = run_record.get("config") if isinstance(run_record, dict) else {}
    if not isinstance(config, dict):
        config = {}
    grid_size = _as_int(config.get("grid_size"), 30)
    for (x, y) in list(occupancy.keys()) + list(resource_heat.keys()):
        if x >= 0 and y >= 0:
            grid_size = max(grid_size, x + 1, y + 1)

    final_agents_raw = end_record.get("final_agents") if isinstance(end_record, dict) else None
    if not isinstance(final_agents_raw, list) or not final_agents_raw:
        final_agents_raw = last_step_agents
    final_agents = [agent for agent in final_agents_raw if isinstance(agent, dict)]
    final_by_name = {
        str(agent.get("name") or f"Agent{agent.get('id')}"): agent
        for agent in final_agents
    }

    initial_names = {
        name for name, track in agent_tracks.items()
        if track.get("parent") == "AgentX"
    }
    for name, agent in final_by_name.items():
        if agent.get("parent") == "AgentX":
            initial_names.add(name)
    if not initial_names and config.get("n_initial_agents") is not None:
        initial_count = _as_int(config.get("n_initial_agents"))
        initial_names = {
            name for name in agent_tracks
            if _as_int(agent_tracks[name].get("id"), 999999) < initial_count
        }

    agent_rows = _build_agent_rows(agent_tracks, final_by_name, initial_names)
    _add_generations(agent_rows)

    summary = _build_summary(
        path,
        run_record or {},
        end_record or {},
        config,
        timeseries,
        agent_rows,
        event_rows,
        interactions,
        llm_call_rows,
        llm_latencies,
        parse_error_counter,
        requested_actions,
        agent_step_count,
        initial_names,
    )

    occupancy_matrix, resource_matrix = _build_heatmaps(
        occupancy, resource_heat, grid_size
    )

    return LogAnalysis(
        path=path,
        summary=summary,
        timeseries=timeseries,
        agent_rows=agent_rows,
        event_rows=event_rows,
        interaction_rows=sorted(
            interactions.values(),
            key=lambda row: (-row["count"], row["kind"], str(row["actor"]), str(row["target"])),
        ),
        llm_call_rows=llm_call_rows,
        occupancy=occupancy_matrix,
        resource_heat=resource_matrix,
        grid_size=grid_size,
        llm_latencies=llm_latencies,
    )


def _add_interaction(
    interactions: dict[tuple[str, str, str], dict[str, Any]],
    event: dict[str, Any],
    detail: dict[str, Any],
) -> None:
    event_type = str(event.get("type") or "")
    actor = str(event.get("actor") or "")
    amount = _as_int(event.get("amount"))

    def add(kind: str, actor_name: str, target_name: str,
            amount_value: int = 0, success: bool | None = None) -> None:
        key = (kind, actor_name, target_name)
        row = interactions.setdefault(
            key,
            {"kind": kind, "actor": actor_name, "target": target_name,
             "count": 0, "amount": 0, "successes": 0},
        )
        row["count"] += 1
        row["amount"] += amount_value
        if success:
            row["successes"] += 1

    if event_type == "attack":
        target = event.get("target")
        if target:
            success = bool(detail.get("success"))
            add("attack", actor, str(target), amount if success else 0, success)
    elif event_type == "share":
        target = event.get("target")
        if target:
            add("share", actor, str(target), amount)
    elif event_type == "reproduce":
        target = event.get("target")
        if target:
            add("reproduce", actor, str(target), amount)
    elif event_type == "message":
        recipients = detail.get("recipients") or []
        if isinstance(recipients, list):
            for recipient in recipients:
                add("message", actor, str(recipient))


def _build_agent_rows(
    tracks: dict[str, dict[str, Any]],
    final_by_name: dict[str, dict[str, Any]],
    initial_names: set[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    names = set(tracks) | set(final_by_name)
    for name in names:
        track = tracks.get(name, {})
        final = final_by_name.get(name, {})
        descendants = final.get("descendants")
        if not isinstance(descendants, list):
            descendants = track.get("descendants") or []
        rows.append({
            "id": _as_int(final.get("id"), _as_int(track.get("id"), 0)),
            "name": name,
            "parent": final.get("parent") or track.get("parent"),
            "generation": 0,
            "initial_agent": name in initial_names,
            "alive": bool(final.get("alive", track.get("last_alive_step") is not None)),
            "cause_of_death": final.get("cause_of_death"),
            "x": _as_int(final.get("x"), 0),
            "y": _as_int(final.get("y"), 0),
            "final_energy": _as_float(final.get("energy")),
            "final_age": _as_int(final.get("age")),
            "descendants_count": len(descendants),
            "descendants": _join_descendants(descendants),
            "first_step": _as_int(track.get("first_step")),
            "last_alive_step": _as_int(track.get("last_alive_step")),
            "alive_steps": _as_int(track.get("alive_steps")),
            "max_energy": _as_float(track.get("max_energy")),
            "min_energy": _as_float(track.get("min_energy")),
            "last_alive_energy": _as_float(track.get("last_alive_energy")),
        })
    rows.sort(key=lambda row: (row["id"], row["name"]))
    return rows


def _join_descendants(values: Iterable[Any]) -> str:
    """Join descendant names with ``;`` for CSV friendliness."""
    return ";".join(str(value) for value in values)


def _add_generations(rows: list[dict[str, Any]]) -> None:
    by_name = {row["name"]: row for row in rows}
    memo: dict[str, int] = {}

    def generation(name: str, visiting: set[str]) -> int:
        if name in memo:
            return memo[name]
        row = by_name.get(name)
        if row is None:
            return 0
        parent = row.get("parent")
        if not parent or parent == "AgentX":
            memo[name] = 0
            return 0
        if name in visiting:
            return 0
        visiting.add(name)
        value = generation(str(parent), visiting) + 1
        visiting.discard(name)
        memo[name] = value
        return value

    for row in rows:
        row["generation"] = generation(row["name"], set())


def _build_heatmaps(
    occupancy: Counter,
    resources: Counter,
    grid_size: int,
) -> tuple[list[list[int]], list[list[int]]]:
    size = max(0, grid_size)
    occupancy_matrix = [[0 for _ in range(size)] for _ in range(size)]
    resource_matrix = [[0 for _ in range(size)] for _ in range(size)]
    for (x, y), count in occupancy.items():
        if 0 <= x < size and 0 <= y < size:
            occupancy_matrix[y][x] = count
    for (x, y), count in resources.items():
        if 0 <= x < size and 0 <= y < size:
            resource_matrix[y][x] = count
    return occupancy_matrix, resource_matrix


def _build_summary(
    path: Path,
    run_record: dict[str, Any],
    end_record: dict[str, Any],
    config: dict[str, Any],
    timeseries: list[dict[str, Any]],
    agent_rows: list[dict[str, Any]],
    event_rows: list[dict[str, Any]],
    interactions: dict[tuple[str, str, str], dict[str, Any]],
    llm_call_rows: list[dict[str, Any]],
    llm_latencies: list[float],
    parse_error_counter: Counter,
    requested_actions: Counter,
    agent_step_count: int,
    initial_names: set[str],
) -> dict[str, Any]:
    final_alive = [row for row in agent_rows if row["alive"]]
    final_energies = [row["final_energy"] for row in final_alive]
    final_ages = [row["final_age"] for row in final_alive]

    populations = [row["population"] for row in timeseries]
    births = sum(row["births"] for row in timeseries)
    deaths = sum(row["deaths"] for row in timeseries)
    attacks = sum(row["attack_attempts"] for row in timeseries)
    attack_successes = sum(row["attack_successes"] for row in timeseries)
    attack_failures = sum(row["attack_failures"] for row in timeseries)
    shares = sum(row["shares"] for row in timeseries)
    share_amount = sum(row["share_amount"] for row in timeseries)
    messages = sum(row["messages"] for row in timeseries)
    message_recipients = sum(row["message_recipients"] for row in timeseries)
    message_characters = sum(row["message_characters"] for row in timeseries)
    resource_gains = sum(row["resource_gains"] for row in timeseries)
    resource_energy = sum(row["resource_energy"] for row in timeseries)
    parse_error_agents = sum(row["parse_error_agents"] for row in timeseries)
    retry_agents = sum(row["retry_agents"] for row in timeseries)

    event_counts: Counter = Counter(str(row.get("type") or "") for row in event_rows)
    death_causes: Counter = Counter(
        str(row.get("cause") or "unknown")
        for row in event_rows
        if row.get("type") == "death"
    )
    if not death_causes:
        death_causes = Counter(
            str(row.get("cause_of_death") or "unknown")
            for row in agent_rows
            if not row["alive"]
        )

    attack_actor: Counter = Counter()
    attack_target: Counter = Counter()
    share_actor: Counter = Counter()
    share_target: Counter = Counter()
    message_actor: Counter = Counter()
    message_target: Counter = Counter()
    reproduce_parent: Counter = Counter()
    for (kind, actor, target), row in interactions.items():
        if kind == "attack":
            attack_actor[actor] += row["count"]
            attack_target[target] += row["count"]
        elif kind == "share":
            share_actor[actor] += row["count"]
            share_target[target] += row["count"]
        elif kind == "message":
            message_actor[actor] += row["count"]
            message_target[target] += row["count"]
        elif kind == "reproduce":
            reproduce_parent[actor] += row["count"]

    def cost_of(row: dict[str, Any]) -> int:
        detail = row.get("detail")
        if isinstance(detail, dict) and detail.get("cost") is not None:
            return _as_int(detail.get("cost"))
        return _as_int(row.get("amount"))

    energy_flow = {
        "move_cost": sum(cost_of(row) for row in event_rows
                         if row.get("type") == "move"),
        "stay_cost": sum(cost_of(row) for row in event_rows
                         if row.get("type") == "stay"),
        "message_cost": sum(cost_of(row) for row in event_rows
                            if row.get("type") == "message"),
        "reproduction_cost": sum(cost_of(row) for row in event_rows
                                 if row.get("type") == "reproduce"),
        "resource_gain": resource_energy,
        "share_transferred": share_amount,
        "attack_stolen": sum(_as_int(row.get("amount")) for row in event_rows
                             if row.get("type") == "attack"
                             and row.get("success") is True),
    }

    llm_attempts = [_as_int(row.get("attempt"), 1) for row in llm_call_rows]
    llm_retries = sum(max(0, attempt - 1) for attempt in llm_attempts)
    llm_errors = sum(1 for row in llm_call_rows if row.get("error"))
    empty_responses = sum(
        1 for row in llm_call_rows
        if _as_int(row.get("response_chars")) == 0
    )
    prompt_chars = [_as_float(row.get("user_chars")) for row in llm_call_rows]
    response_chars = [_as_float(row.get("response_chars")) for row in llm_call_rows]

    initial_population = _as_int(
        config.get("n_initial_agents"),
        len(initial_names) or (timeseries[0]["population_start"] if timeseries else 0),
    )
    initial_survivors = sum(
        1 for row in agent_rows if row["initial_agent"] and row["alive"]
    )

    summary: dict[str, Any] = {
        "log": str(path),
        "run": {
            "model": run_record.get("model") or config.get("model"),
            "seed": run_record.get("seed", config.get("seed")),
            "started_at": run_record.get("started_at"),
            "version": run_record.get("version"),
            "config": config,
        },
        "end": {
            "step": end_record.get("step"),
            "reason": end_record.get("reason"),
            "finished_at": end_record.get("finished_at"),
        },
        "steps": {
            "count": len(timeseries),
            "first": timeseries[0]["step"] if timeseries else None,
            "last": timeseries[-1]["step"] if timeseries else None,
        },
        "population": {
            "initial": initial_population,
            "initial_survivors": initial_survivors,
            "initial_survival_rate": _safe_div(initial_survivors, initial_population),
            "final": len(final_alive),
            "peak": max(populations) if populations else len(final_alive),
            "minimum": min(populations) if populations else len(final_alive),
            "total_agents_seen": len(agent_rows),
            "births": births,
            "deaths": deaths,
            "net_growth": births - deaths,
        },
        "energy": {
            "final": _describe(final_energies),
            "mean_over_steps": _mean(row["mean_energy"] for row in timeseries),
            "gini_final": _gini(final_energies),
            "gini_mean": _mean(row["gini_energy"] for row in timeseries),
            "total_final": sum(final_energies),
            "flow": energy_flow,
        },
        "events": {
            "total": len(event_rows),
            "counts": dict(sorted(event_counts.items())),
            "death_causes": dict(sorted(death_causes.items())),
            "action_counts": {
                "move": event_counts.get("move", 0),
                "stay": event_counts.get("stay", 0),
                "reproduce": event_counts.get("reproduce", 0),
            },
            "attack": {
                "attempts": attacks,
                "successes": attack_successes,
                "failures": attack_failures,
                "success_rate": _safe_div(attack_successes, attacks),
                "energy_stolen": energy_flow["attack_stolen"],
                "top_attackers": _top(attack_actor),
                "top_targets": _top(attack_target),
            },
            "share": {
                "count": shares,
                "energy": share_amount,
                "top_senders": _top(share_actor),
                "top_receivers": _top(share_target),
            },
            "message": {
                "count": messages,
                "recipients": message_recipients,
                "characters": message_characters,
                "top_senders": _top(message_actor),
                "top_receivers": _top(message_target),
            },
            "reproduce": {
                "count": births,
                "top_parents": _top(reproduce_parent),
            },
            "resource_gains": resource_gains,
            "resource_energy": resource_energy,
        },
        "llm": {
            "calls": len(llm_call_rows),
            "errors": llm_errors,
            "error_rate": _safe_div(llm_errors, len(llm_call_rows)),
            "retries": llm_retries,
            "max_attempt": max(llm_attempts) if llm_attempts else 0,
            "latency_ms": _describe(llm_latencies),
            "prompt_chars": _describe(prompt_chars),
            "response_chars": _describe(response_chars),
            "empty_responses": empty_responses,
            "agent_steps": agent_step_count,
            "parse_error_agents": parse_error_agents,
            "parse_error_rate": _safe_div(parse_error_agents, agent_step_count),
            "retry_agents": retry_agents,
            "retry_rate": _safe_div(retry_agents, agent_step_count),
            "parse_error_messages": _top(parse_error_counter),
            "requested_actions": dict(sorted(requested_actions.items())),
        },
        "agents": {
            "total": len(agent_rows),
            "alive": len(final_alive),
            "dead": len(agent_rows) - len(final_alive),
            "initial": len(initial_names),
            "initial_alive": initial_survivors,
            "final_age": _describe(final_ages),
            "max_age": max((row["final_age"] for row in agent_rows), default=0),
            "max_descendants": max(
                (row["descendants_count"] for row in agent_rows), default=0
            ),
            "top_by_energy": [
                {
                    "name": row["name"],
                    "energy": row["final_energy"],
                    "age": row["final_age"],
                    "descendants": row["descendants_count"],
                }
                for row in sorted(
                    final_alive, key=lambda row: row["final_energy"], reverse=True
                )[:10]
            ],
            "top_by_age": [
                {
                    "name": row["name"],
                    "age": row["final_age"],
                    "energy": row["final_energy"],
                    "alive": row["alive"],
                    "cause_of_death": row["cause_of_death"],
                }
                for row in sorted(
                    agent_rows, key=lambda row: row["final_age"], reverse=True
                )[:10]
            ],
            "top_by_descendants": [
                {
                    "name": row["name"],
                    "descendants": row["descendants_count"],
                    "alive": row["alive"],
                }
                for row in sorted(
                    agent_rows, key=lambda row: row["descendants_count"], reverse=True
                )[:10]
            ],
        },
        "lineage": {},
        "files": [],
    }

    generation_counts: Counter = Counter(row["generation"] for row in agent_rows)
    summary["lineage"] = {
        "max_generation": max(generation_counts, default=0),
        "generation_counts": {
            str(generation): count for generation, count in sorted(generation_counts.items())
        },
    }
    return summary


# ---------------------------------------------------------------------------
# CSV and Markdown output
# ---------------------------------------------------------------------------


def _write_csv(path: Path, fieldnames: Iterable[str],
               rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            prepared = dict(row)
            if isinstance(prepared.get("detail"), dict):
                prepared["detail"] = json.dumps(
                    prepared["detail"], ensure_ascii=False, separators=(",", ":")
                )
            writer.writerow(prepared)


def _markdown_table(headers: Iterable[str], rows: Iterable[Iterable[Any]]) -> str:
    headers = list(headers)
    rows = [list(row) for row in rows]
    if not rows:
        return "_データなし_\n"
    lines = [
        "| " + " | ".join(str(header) for header in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(value) for value in row) + " |")
    return "\n".join(lines) + "\n"


def write_summary_markdown(path: Path, analysis: LogAnalysis) -> None:
    summary = analysis.summary
    run = summary["run"]
    config = run.get("config") or {}
    population = summary["population"]
    energy = summary["energy"]
    events = summary["events"]
    attack = events["attack"]
    share = events["share"]
    message = events["message"]
    reproduce = events["reproduce"]
    llm = summary["llm"]
    agents = summary["agents"]
    lineage = summary["lineage"]

    lines: list[str] = []
    lines.append(f"# LLM Survival 解析レポート: {analysis.path.stem}\n\n")
    lines.append("## 実行概要\n\n")
    lines.append(_markdown_table(
        ("項目", "値"),
        (
            ("ログ", f"`{summary['log']}`"),
            ("モデル", run.get("model")),
            ("seed", run.get("seed")),
            ("開始", run.get("started_at")),
            ("終了", summary["end"].get("finished_at")),
            ("終了理由", summary["end"].get("reason")),
            ("終了ステップ", summary["end"].get("step")),
            ("記録ステップ数", summary["steps"]["count"]),
            ("grid_size", config.get("grid_size")),
            ("初期エージェント数", config.get("n_initial_agents")),
            ("最大ステップ", config.get("max_steps")),
            ("視界半径", config.get("view_radius")),
            ("通信半径", config.get("message_radius")),
            ("課題", config.get("task")),
        ),
    ))

    lines.append("\n## 人口と生存\n\n")
    lines.append(_markdown_table(
        ("指標", "値"),
        (
            ("初期人口", population["initial"]),
            ("最終人口", population["final"]),
            ("ピーク人口", population["peak"]),
            ("最小人口", population["minimum"]),
            ("観測されたエージェント数", population["total_agents_seen"]),
            ("出生数", population["births"]),
            ("死亡数", population["deaths"]),
            ("純増", population["net_growth"]),
            ("初期エージェント生存数", population["initial_survivors"]),
            ("初期エージェント生存率", population["initial_survival_rate"]),
        ),
    ))

    lines.append("\n## エネルギー\n\n")
    lines.append(_markdown_table(
        ("指標", "値"),
        (
            ("最終総エネルギー", energy["total_final"]),
            ("最終平均エネルギー", energy["final"]["mean"]),
            ("最終中央値", energy["final"]["median"]),
            ("最終最小", energy["final"]["min"]),
            ("最終最大", energy["final"]["max"]),
            ("最終Gini係数", energy["gini_final"]),
            ("Gini係数（ステップ平均）", energy["gini_mean"]),
            ("資源取得エネルギー", energy["flow"]["resource_gain"]),
            ("移動コスト", energy["flow"]["move_cost"]),
            ("滞在コスト", energy["flow"]["stay_cost"]),
            ("メッセージコスト", energy["flow"]["message_cost"]),
            ("繁殖コスト", energy["flow"]["reproduction_cost"]),
            ("共有エネルギー", energy["flow"]["share_transferred"]),
            ("攻撃で奪ったエネルギー", energy["flow"]["attack_stolen"]),
        ),
    ))

    lines.append("\n## 行動とイベント\n\n")
    lines.append(_markdown_table(
        ("項目", "値"),
        (
            ("移動", events["action_counts"]["move"]),
            ("滞在", events["action_counts"]["stay"]),
            ("繁殖", reproduce["count"]),
            ("攻撃試行", attack["attempts"]),
            ("攻撃成功", attack["successes"]),
            ("攻撃成功率", attack["success_rate"]),
            ("共有回数", share["count"]),
            ("共有エネルギー", share["energy"]),
            ("メッセージ数", message["count"]),
            ("メッセージ受信数", message["recipients"]),
            ("メッセージ文字数", message["characters"]),
            ("資源取得回数", events["resource_gains"]),
        ),
    ))

    lines.append("\n### 死因\n\n")
    lines.append(_markdown_table(
        ("死因", "件数"),
        sorted(events["death_causes"].items(), key=lambda item: -item[1]),
    ))

    lines.append("\n### 攻撃・共有・メッセージ\n\n")
    lines.append("**攻撃回数（行為者）**\n")
    lines.append(_markdown_table(
        ("エージェント", "回数"),
        [(row["name"], row["count"]) for row in attack["top_attackers"]],
    ))
    lines.append("\n**攻撃回数（対象）**\n")
    lines.append(_markdown_table(
        ("エージェント", "回数"),
        [(row["name"], row["count"]) for row in attack["top_targets"]],
    ))
    lines.append("\n**共有回数（送信者）**\n")
    lines.append(_markdown_table(
        ("エージェント", "回数"),
        [(row["name"], row["count"]) for row in share["top_senders"]],
    ))
    lines.append("\n**メッセージ送信数**\n")
    lines.append(_markdown_table(
        ("エージェント", "回数"),
        [(row["name"], row["count"]) for row in message["top_senders"]],
    ))
    lines.append("\n**繁殖回数（親）**\n")
    lines.append(_markdown_table(
        ("エージェント", "回数"),
        [(row["name"], row["count"]) for row in reproduce["top_parents"]],
    ))

    lines.append("\n## LLM 呼び出し\n\n")
    lines.append(_markdown_table(
        ("指標", "値"),
        (
            ("LLM 呼び出し回数", llm["calls"]),
            ("エラー数", llm["errors"]),
            ("エラー率", llm["error_rate"]),
            ("リトライ回数", llm["retries"]),
            ("最大試行回数", llm["max_attempt"]),
            ("平均レイテンシ (ms)", llm["latency_ms"]["mean"]),
            ("中央値レイテンシ (ms)", llm["latency_ms"]["median"]),
            ("p95 レイテンシ (ms)", llm["latency_ms"]["p95"]),
            ("最大レイテンシ (ms)", llm["latency_ms"]["max"]),
            ("平均プロンプト文字数", llm["prompt_chars"]["mean"]),
            ("平均応答文字数", llm["response_chars"]["mean"]),
            ("空応答数", llm["empty_responses"]),
            ("パースエラーが発生したエージェントステップ", llm["parse_error_agents"]),
            ("パースエラー率", llm["parse_error_rate"]),
            ("リトライしたエージェントステップ", llm["retry_agents"]),
            ("リトライ率", llm["retry_rate"]),
        ),
    ))
    if llm["parse_error_messages"]:
        lines.append("\n**パースエラー内訳**\n")
        lines.append(_markdown_table(
            ("メッセージ", "件数"),
            [(row["name"], row["count"]) for row in llm["parse_error_messages"]],
        ))
    if llm["requested_actions"]:
        lines.append("\n**要求された Next Action**\n")
        lines.append(_markdown_table(
            ("Action", "件数"),
            sorted(llm["requested_actions"].items(), key=lambda item: -item[1]),
        ))

    lines.append("\n## エージェント\n\n")
    lines.append(f"- 最終生存: {agents['alive']}\n")
    lines.append(f"- 死亡: {agents['dead']}\n")
    lines.append(f"- 最大年齢: {agents['max_age']}\n")
    lines.append(f"- 最大子孫数: {agents['max_descendants']}\n")
    lines.append(f"- 最大世代: {lineage['max_generation']}\n")

    lines.append("\n### 最終エネルギー上位\n\n")
    lines.append(_markdown_table(
        ("エージェント", "Energy", "Age", "子孫数"),
        [(row["name"], row["energy"], row["age"], row["descendants"])
         for row in agents["top_by_energy"]],
    ))
    lines.append("\n### 長寿上位\n\n")
    lines.append(_markdown_table(
        ("エージェント", "Age", "Energy", "生存", "死因"),
        [(row["name"], row["age"], row["energy"], row["alive"], row["cause_of_death"])
         for row in agents["top_by_age"]],
    ))
    lines.append("\n### 子孫数上位\n\n")
    lines.append(_markdown_table(
        ("エージェント", "子孫数", "生存"),
        [(row["name"], row["descendants"], row["alive"])
         for row in agents["top_by_descendants"]],
    ))

    lines.append("\n## 生成ファイル\n\n")
    for name in summary["files"]:
        lines.append(f"- `{name}`\n")

    path.write_text("".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def _load_plotting():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        plt.rcParams.update({
            "figure.dpi": 120,
            "savefig.bbox": "tight",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 10,
        })
        return plt, np
    except ImportError:
        return None, None


def _series(rows: list[dict[str, Any]], key: str) -> list[float]:
    return [_as_float(row.get(key)) for row in rows]


def _plot_overview(analysis: LogAnalysis, output_dir: Path, plt, np) -> Path:
    rows = analysis.timeseries
    steps = _series(rows, "step")
    fig, axes = plt.subplots(3, 2, figsize=(15, 13), sharex=True)
    fig.suptitle(f"LLM Survival overview: {analysis.path.stem}",
                 fontsize=16, fontweight="bold")

    ax = axes[0, 0]
    ax.plot(steps, _series(rows, "population"), color="#1b9e77", lw=2, label="Population")
    ax.plot(steps, _series(rows, "population_start"), color="#7570b3",
            lw=1, ls="--", alpha=0.7, label="Population at step start")
    ax.set_ylabel("Population")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.bar(steps, _series(rows, "births"), color="#1b9e77", alpha=0.8, label="Births")
    ax.bar(steps, [-value for value in _series(rows, "deaths")],
           color="#d95f02", alpha=0.8, label="Deaths")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Events per step")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.fill_between(steps, _series(rows, "p10_energy"), _series(rows, "p90_energy"),
                    color="#1b9e77", alpha=0.15, label="p10-p90")
    ax.fill_between(steps, _series(rows, "p25_energy"), _series(rows, "p75_energy"),
                    color="#1b9e77", alpha=0.30, label="p25-p75")
    ax.plot(steps, _series(rows, "median_energy"), color="#1b9e77",
            lw=2, label="Median")
    ax.plot(steps, _series(rows, "mean_energy"), color="#d95f02",
            lw=1.5, label="Mean")
    ax.set_ylabel("Energy")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.plot(steps, _series(rows, "gini_energy"), color="#e7298a", lw=2,
            label="Gini coefficient")
    ax.set_ylabel("Gini")
    ax2 = ax.twinx()
    ax2.plot(steps, _series(rows, "low_energy_agents"), color="#7570b3",
             lw=1.2, alpha=0.8, label=f"Agents with <= {LOW_ENERGY_THRESHOLD} energy")
    ax2.set_ylabel("Low-energy agents")
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, fontsize=8, loc="upper left")

    ax = axes[2, 0]
    ax.stackplot(
        steps,
        _series(rows, "moves"),
        _series(rows, "stays"),
        _series(rows, "reproduces"),
        labels=["Move", "Stay", "Reproduce"],
        colors=["#1b9e77", "#7570b3", "#d95f02"],
        alpha=0.9,
    )
    ax.set_ylabel("Actions per step")
    ax.set_xlabel("Step")
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[2, 1]
    ax.plot(steps, _series(rows, "attack_attempts"), color="#d95f02",
            label="Attack attempts")
    ax.plot(steps, _series(rows, "attack_successes"), color="#e7298a",
            label="Attack successes")
    ax.plot(steps, _series(rows, "shares"), color="#1b9e77", label="Shares")
    ax.plot(steps, _series(rows, "messages"), color="#7570b3",
            alpha=0.8, label="Messages")
    ax.set_ylabel("Events per step")
    ax.set_xlabel("Step")
    ax.legend(fontsize=8)

    path = output_dir / "overview.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _plot_energy(analysis: LogAnalysis, output_dir: Path, plt, np) -> Path:
    rows = analysis.timeseries
    steps = _series(rows, "step")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(f"Energy distribution: {analysis.path.stem}",
                 fontsize=15, fontweight="bold")

    ax = axes[0, 0]
    ax.fill_between(steps, _series(rows, "p10_energy"), _series(rows, "p90_energy"),
                    color="#1b9e77", alpha=0.15, label="p10-p90")
    ax.fill_between(steps, _series(rows, "p25_energy"), _series(rows, "p75_energy"),
                    color="#1b9e77", alpha=0.30, label="p25-p75")
    ax.plot(steps, _series(rows, "median_energy"), color="#1b9e77", lw=2, label="Median")
    ax.plot(steps, _series(rows, "mean_energy"), color="#d95f02", lw=1.5, label="Mean")
    ax.set_title("Energy percentiles")
    ax.set_xlabel("Step")
    ax.set_ylabel("Energy")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(steps, _series(rows, "total_energy"), color="#7570b3", lw=2,
            label="Total energy")
    ax.set_ylabel("Total energy")
    ax.set_xlabel("Step")
    ax2 = ax.twinx()
    ax2.plot(steps, _series(rows, "mean_energy"), color="#d95f02", lw=1.2,
             label="Mean energy")
    ax2.set_ylabel("Mean energy")
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, fontsize=8, loc="upper left")

    ax = axes[1, 0]
    ax.plot(steps, _series(rows, "low_energy_agents"), color="#e7298a", lw=2)
    ax.set_title(f"Agents with <= {LOW_ENERGY_THRESHOLD} energy")
    ax.set_xlabel("Step")
    ax.set_ylabel("Agents")

    ax = axes[1, 1]
    alive = [row["final_energy"] for row in analysis.agent_rows if row["alive"]]
    dead = [row["final_energy"] for row in analysis.agent_rows if not row["alive"]]
    if alive or dead:
        bins = min(20, max(5, len(alive) + len(dead)))
        ax.hist([alive, dead], bins=bins, stacked=True,
                color=["#1b9e77", "#d95f02"], alpha=0.8,
                label=["Alive", "Dead"])
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "No final agents", ha="center", va="center")
    ax.set_title("Final energy distribution")
    ax.set_xlabel("Energy")
    ax.set_ylabel("Agents")

    path = output_dir / "energy_distribution.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _plot_events(analysis: LogAnalysis, output_dir: Path, plt, np) -> Path:
    rows = analysis.timeseries
    steps = _series(rows, "step")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(f"Events and social actions: {analysis.path.stem}",
                 fontsize=15, fontweight="bold")

    counts = analysis.summary["events"]["counts"]
    ax = axes[0, 0]
    if counts:
        names = list(counts)
        values = [counts[name] for name in names]
        positions = np.arange(len(names))
        ax.bar(positions, values, color="#1b9e77")
        ax.set_xticks(positions)
        ax.set_xticklabels(names, rotation=35, ha="right")
    else:
        ax.text(0.5, 0.5, "No events", ha="center", va="center")
    ax.set_title("Event totals")
    ax.set_ylabel("Count")

    causes = analysis.summary["events"]["death_causes"]
    ax = axes[0, 1]
    if causes:
        names = list(causes)
        values = [causes[name] for name in names]
        positions = np.arange(len(names))
        ax.bar(positions, values, color="#d95f02")
        ax.set_xticks(positions)
        ax.set_xticklabels(names, rotation=20, ha="right")
    else:
        ax.text(0.5, 0.5, "No deaths", ha="center", va="center")
    ax.set_title("Death causes")
    ax.set_ylabel("Count")

    ax = axes[1, 0]
    ax.plot(steps, _series(rows, "attack_attempts"), color="#d95f02",
            label="Attempts")
    ax.plot(steps, _series(rows, "attack_successes"), color="#e7298a",
            label="Successes")
    ax.set_title("Attacks per step")
    ax.set_xlabel("Step")
    ax.set_ylabel("Count")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.plot(steps, _series(rows, "shares"), color="#1b9e77", label="Shares")
    ax.plot(steps, _series(rows, "messages"), color="#7570b3", label="Messages")
    ax.set_title("Shares and messages per step")
    ax.set_xlabel("Step")
    ax.set_ylabel("Count")
    ax.legend(fontsize=8)

    path = output_dir / "events.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _plot_llm(analysis: LogAnalysis, output_dir: Path, plt, np) -> Path:
    rows = analysis.timeseries
    steps = _series(rows, "step")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(f"LLM calls: {analysis.path.stem}",
                 fontsize=15, fontweight="bold")

    ax = axes[0, 0]
    ax.plot(steps, _series(rows, "llm_latency_mean_ms"), color="#1b9e77",
            label="Mean latency")
    ax.plot(steps, _series(rows, "llm_latency_p95_ms"), color="#d95f02",
            label="p95 latency")
    ax.set_title("Latency per step")
    ax.set_xlabel("Step")
    ax.set_ylabel("ms")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.bar(steps, _series(rows, "llm_calls"), color="#7570b3", alpha=0.7,
           label="Calls")
    ax.set_ylabel("Calls")
    ax.set_xlabel("Step")
    ax2 = ax.twinx()
    ax2.plot(steps, _series(rows, "llm_errors"), color="#e7298a", label="Errors")
    ax2.set_ylabel("Errors")
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, fontsize=8, loc="upper left")

    ax = axes[1, 0]
    ax.plot(steps, _series(rows, "mean_attempts"), color="#1b9e77",
            label="Mean attempts")
    ax.plot(steps, _series(rows, "retry_agents"), color="#d95f02",
            label="Agents retried")
    ax.plot(steps, _series(rows, "parse_error_agents"), color="#e7298a",
            label="Agents with parse errors")
    ax.set_title("Retries and parse errors")
    ax.set_xlabel("Step")
    ax.set_ylabel("Count")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    if analysis.llm_latencies:
        ax.hist(analysis.llm_latencies, bins=40, color="#1b9e77", alpha=0.8)
        ax.axvline(_median(analysis.llm_latencies), color="#d95f02", ls="--",
                   label="Median")
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "No latency data", ha="center", va="center")
    ax.set_title("Latency distribution")
    ax.set_xlabel("ms")
    ax.set_ylabel("Calls")

    path = output_dir / "llm_performance.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _plot_agents(analysis: LogAnalysis, output_dir: Path, plt, np) -> Path:
    rows = analysis.agent_rows
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(f"Agent outcomes: {analysis.path.stem}",
                 fontsize=15, fontweight="bold")

    ax = axes[0, 0]
    alive = [row for row in rows if row["alive"]]
    dead = [row for row in rows if not row["alive"]]
    if alive:
        ax.scatter([row["final_age"] for row in alive],
                   [row["final_energy"] for row in alive],
                   color="#1b9e77", s=28, label="Alive")
    if dead:
        ax.scatter([row["final_age"] for row in dead],
                   [row["final_energy"] for row in dead],
                   color="#d95f02", s=28, alpha=0.6, label="Dead")
    ax.set_title("Final age vs final energy")
    ax.set_xlabel("Age (steps)")
    ax.set_ylabel("Energy")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ages = [row["final_age"] for row in rows]
    if ages:
        bins = min(20, max(5, len(ages)))
        ax.hist(ages, bins=bins, color="#7570b3", alpha=0.8)
    else:
        ax.text(0.5, 0.5, "No agents", ha="center", va="center")
    ax.set_title("Age at final record")
    ax.set_xlabel("Age (steps)")
    ax.set_ylabel("Agents")

    ax = axes[1, 0]
    descendants = [row["descendants_count"] for row in rows]
    if descendants:
        bins = min(20, max(5, max(descendants) + 1))
        ax.hist(descendants, bins=bins, color="#1b9e77", alpha=0.8)
    else:
        ax.text(0.5, 0.5, "No agents", ha="center", va="center")
    ax.set_title("Number of direct descendants")
    ax.set_xlabel("Descendants")
    ax.set_ylabel("Agents")

    ax = axes[1, 1]
    generation_counts = analysis.summary["lineage"]["generation_counts"]
    if generation_counts:
        names = [str(name) for name in generation_counts]
        values = [generation_counts[name] for name in names]
        positions = np.arange(len(names))
        ax.bar(positions, values, color="#d95f02")
        ax.set_xticks(positions)
        ax.set_xticklabels(names)
    else:
        ax.text(0.5, 0.5, "No lineage data", ha="center", va="center")
    ax.set_title("Agents by generation")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Agents")

    path = output_dir / "agents.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _plot_spatial(analysis: LogAnalysis, output_dir: Path, plt, np) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle(f"Spatial activity: {analysis.path.stem}",
                 fontsize=15, fontweight="bold")

    occupancy = np.array(analysis.occupancy, dtype=float)
    resource = np.array(analysis.resource_heat, dtype=float)

    ax = axes[0]
    image = ax.imshow(occupancy, origin="upper", cmap="viridis", aspect="equal")
    ax.set_title("Agent occupancy (agent-steps per cell)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[1]
    image = ax.imshow(resource, origin="upper", cmap="YlGn", aspect="equal")
    ax.set_title("Energy sources (presence per step)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    path = output_dir / "spatial_heatmap.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def create_plots(analysis: LogAnalysis, output_dir: Path) -> list[str]:
    """Create figures; return generated file names relative to output_dir."""
    plt, np = _load_plotting()
    if plt is None:
        print("warning: matplotlib is not installed; skipping figures",
              file=sys.stderr)
        return []

    creators = (
        _plot_overview,
        _plot_energy,
        _plot_events,
        _plot_llm,
        _plot_agents,
        _plot_spatial,
    )
    generated: list[str] = []
    for creator in creators:
        try:
            path = creator(analysis, output_dir, plt, np)
            generated.append(path.name)
        except Exception as error:  # keep the report even if one figure fails
            print(f"warning: failed to create {creator.__name__}: {error}",
                  file=sys.stderr)
    return generated


# ---------------------------------------------------------------------------
# Output orchestration
# ---------------------------------------------------------------------------


def write_outputs(
    analysis: LogAnalysis,
    output_dir: Path,
    *,
    plots: bool = True,
) -> list[Path]:
    """Write all report files for one analyzed log."""
    output_dir.mkdir(parents=True, exist_ok=True)
    files: list[str] = []

    timeseries_path = output_dir / "timeseries.csv"
    _write_csv(timeseries_path, TIMESERIES_COLUMNS, analysis.timeseries)
    files.append(timeseries_path.name)

    agents_path = output_dir / "agents.csv"
    _write_csv(agents_path, AGENT_COLUMNS, analysis.agent_rows)
    files.append(agents_path.name)

    events_path = output_dir / "events.csv"
    _write_csv(events_path, EVENT_COLUMNS, analysis.event_rows)
    files.append(events_path.name)

    interactions_path = output_dir / "interactions.csv"
    _write_csv(interactions_path, INTERACTION_COLUMNS, analysis.interaction_rows)
    files.append(interactions_path.name)

    llm_path = output_dir / "llm_calls.csv"
    _write_csv(llm_path, LLM_CALL_COLUMNS, analysis.llm_call_rows)
    files.append(llm_path.name)

    if plots:
        files.extend(create_plots(analysis, output_dir))

    files.extend(["summary.json", "summary.md"])
    analysis.summary["files"] = files
    summary_json = output_dir / "summary.json"
    summary_json.write_text(
        json.dumps(analysis.summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    summary_md = output_dir / "summary.md"
    write_summary_markdown(summary_md, analysis)

    return [output_dir / name for name in files]


def write_index(analyses: list[tuple[LogAnalysis, Path]], output_dir: Path) -> None:
    """Write an index of all analyzed logs."""
    if not analyses:
        return
    rows = []
    for analysis, directory in analyses:
        summary = analysis.summary
        rows.append({
            "log": str(analysis.path),
            "report": str(directory.relative_to(output_dir)),
            "model": summary["run"].get("model") or "",
            "seed": summary["run"].get("seed"),
            "steps": summary["steps"].get("last"),
            "end_reason": summary["end"].get("reason") or "",
            "final_population": summary["population"]["final"],
            "peak_population": summary["population"]["peak"],
            "births": summary["population"]["births"],
            "deaths": summary["population"]["deaths"],
            "attacks": summary["events"]["attack"]["attempts"],
            "attack_successes": summary["events"]["attack"]["successes"],
            "shares": summary["events"]["share"]["count"],
            "messages": summary["events"]["message"]["count"],
            "llm_calls": summary["llm"]["calls"],
            "llm_errors": summary["llm"]["errors"],
            "latency_mean_ms": summary["llm"]["latency_ms"]["mean"],
        })

    index_csv = output_dir / "index.csv"
    columns = tuple(rows[0].keys())
    _write_csv(index_csv, columns, rows)

    lines = ["# LLM Survival 解析インデックス\n\n"]
    lines.append(_markdown_table(
        ("ログ", "モデル", "seed", "ステップ", "終了理由", "最終人口",
         "出生", "死亡", "攻撃成功", "LLM calls", "平均 latency (ms)", "レポート"),
        [
            (
                Path(row["log"]).name,
                row["model"],
                row["seed"],
                row["steps"],
                row["end_reason"],
                row["final_population"],
                row["births"],
                row["deaths"],
                row["attack_successes"],
                row["llm_calls"],
                row["latency_mean_ms"],
                f"[summary]({row['report']}/summary.md)",
            )
            for row in rows
        ],
    ))
    (output_dir / "index.md").write_text("".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _expand_inputs(raw_inputs: Iterable[str]) -> list[Path]:
    paths: list[Path] = []
    for raw in raw_inputs:
        if any(character in raw for character in "*?["):
            matches = [Path(path) for path in glob.glob(raw)]
        else:
            path = Path(raw)
            if path.is_dir():
                matches = sorted(path.glob("*.jsonl")) + sorted(path.glob("*.json"))
            elif path.is_file():
                matches = [path]
            else:
                matches = []
        if not matches and not any(character in raw for character in "*?["):
            print(f"warning: input not found: {raw}", file=sys.stderr)
        paths.extend(matches)
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(path)
    return unique


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze LLM survival logs and write reports to assets."
    )
    parser.add_argument(
        "-i", "--input", nargs="+", default=list(DEFAULT_INPUTS),
        metavar="PATH",
        help="log file, directory, or glob (default: logs)",
    )
    parser.add_argument(
        "-o", "--output", default=str(DEFAULT_OUTPUT), metavar="DIR",
        help=f"output directory (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--no-plots", action="store_true",
        help="write CSV/JSON/Markdown but skip PNG figures",
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="suppress per-file progress messages",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    inputs = _expand_inputs(args.input)
    if not inputs:
        print("error: no input logs found", file=sys.stderr)
        return 1

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    analyses: list[tuple[LogAnalysis, Path]] = []
    used_directories: set[str] = set()

    for path in inputs:
        if not args.quiet:
            print(f"analyzing {path} ...")
        try:
            analysis = analyze_log(path)
        except (OSError, ValueError, json.JSONDecodeError) as error:
            print(f"warning: failed to read {path}: {error}", file=sys.stderr)
            continue
        if analysis is None:
            if not args.quiet:
                print(f"  skipped (not an LLM survival log)")
            continue

        stem = path.stem
        directory_name = stem
        counter = 2
        while directory_name in used_directories:
            directory_name = f"{stem}_{counter}"
            counter += 1
        used_directories.add(directory_name)
        target = output_dir / directory_name

        if not args.quiet:
            print(f"  writing {target} ...")
        try:
            written = write_outputs(analysis, target, plots=not args.no_plots)
        except OSError as error:
            print(f"warning: failed to write {target}: {error}", file=sys.stderr)
            continue
        analyses.append((analysis, target))
        if not args.quiet:
            print(f"  wrote {len(written)} files")

    if not analyses:
        print("error: no analyzable survival logs found", file=sys.stderr)
        return 1

    write_index(analyses, output_dir)
    if not args.quiet:
        print(f"done: {len(analyses)} log(s) -> {output_dir}")
        print(f"index: {output_dir / 'index.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
