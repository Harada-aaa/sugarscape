"""Logging for the LLM survival simulation."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import SurvivalConfig


class NullLogger:
    def log_run(self, system_prompt: str) -> None:
        pass

    def log_llm(self, step: int, agent: str, attempt: int, system_prompt: str,
                user_prompt: str, response: str, error: str | None,
                latency_ms: float) -> None:
        pass

    def log_step(self, step: int, num_agents: int, order: list[str],
                 resources: list[list[int]], agents: list[dict[str, Any]],
                 events: list[dict[str, Any]]) -> None:
        pass

    def log_end(self, step: int, reason: str,
                final_agents: list[dict[str, Any]]) -> None:
        pass

    def close(self) -> None:
        pass


class SurvivalLogger:
    def __init__(self, config: SurvivalConfig):
        self.config = config
        self.log_format = config.log_format
        self._lock = threading.Lock()
        self._records: list[dict[str, Any]] = []
        self._file = None
        self._closed = False
        self.path: Path | None = None
        if config.logfile:
            self.path = Path(config.logfile)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.log_format == "jsonl":
                self._file = open(self.path, "w", encoding="utf-8")

    def _write(self, record: dict[str, Any]) -> None:
        with self._lock:
            if self._closed:
                return
            if self.log_format == "jsonl" and self._file is not None:
                self._file.write(json.dumps(record, ensure_ascii=False) + "\n")
                self._file.flush()
            else:
                self._records.append(record)

    def log_run(self, system_prompt: str) -> None:
        self._write({
            "type": "run",
            "version": 2,
            "seed": self.config.seed,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "config": self.config.to_dict(),
            "system_prompt": system_prompt,
        })

    def log_llm(self, step: int, agent: str, attempt: int, system_prompt: str,
                user_prompt: str, response: str, error: str | None,
                latency_ms: float) -> None:
        self._write({
            "type": "llm",
            "step": step,
            "agent": agent,
            "attempt": attempt,
            "system": system_prompt,
            "user": user_prompt,
            "response": response,
            "error": error,
            "latency_ms": round(latency_ms, 3),
        })

    def log_step(self, step: int, num_agents: int, order: list[str],
                 resources: list[list[int]], agents: list[dict[str, Any]],
                 events: list[dict[str, Any]]) -> None:
        self._write({
            "type": "step",
            "step": step,
            "num_agents": num_agents,
            "order": order,
            "resources": resources,
            "agents": agents,
            "events": events,
        })

    def log_end(self, step: int, reason: str,
                final_agents: list[dict[str, Any]]) -> None:
        self._write({
            "type": "end",
            "step": step,
            "reason": reason,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "final_agents": final_agents,
        })

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._file is not None:
                self._file.close()
                self._file = None
            if self.log_format == "json" and self.path is not None and self._records:
                with open(self.path, "w", encoding="utf-8") as log_file:
                    json.dump(self._records, log_file, ensure_ascii=False, indent=2)
                    log_file.write("\n")


def create_logger(config: SurvivalConfig):
    if not config.logfile:
        return NullLogger()
    return SurvivalLogger(config)
