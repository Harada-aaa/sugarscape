"""Ollama native chat API client."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from .base import call_with_retries


class OllamaClient:
    def __init__(self, endpoint: str, model: str, timeout: float,
                 max_tokens: int = 10_000, top_p: float = 1.0,
                 options: dict[str, Any] | None = None,
                 retries: int = 2):
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.options = dict(options or {})
        self.retries = retries

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        return call_with_retries(
            lambda: self._complete_once(system_prompt, user_prompt),
            self.retries,
        )

    def _complete_once(self, system_prompt: str, user_prompt: str) -> str:
        options = {"num_predict": self.max_tokens, "top_p": self.top_p}
        options.update(self.options)
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": options,
        }
        request = urllib.request.Request(
            f"{self.endpoint}/api/chat",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                response_body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            details = error.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"Ollama request failed ({error.code}): {details or error.reason}"
            ) from error

        try:
            return str(response_body["message"]["content"])
        except (KeyError, TypeError) as error:
            raise RuntimeError(f"unexpected Ollama response: {response_body!r}") from error
