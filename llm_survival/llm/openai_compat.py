"""OpenAI-compatible chat completions client (vLLM, OpenAI, and similar)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

from .base import call_with_retries


class OpenAICompatClient:
    def __init__(self, endpoint: str, model: str, timeout: float,
                 max_tokens: int = 10_000, top_p: float = 1.0,
                 api_key_env: str | None = None,
                 options: dict[str, Any] | None = None,
                 retries: int = 2):
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.api_key_env = api_key_env
        self.options = dict(options or {})
        self.retries = retries

    def _api_key(self) -> str | None:
        if self.api_key_env:
            return os.environ.get(self.api_key_env)
        return os.environ.get("OPENAI_API_KEY")

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        return call_with_retries(
            lambda: self._complete_once(system_prompt, user_prompt),
            self.retries,
        )

    def _complete_once(self, system_prompt: str, user_prompt: str) -> str:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
            "stream": False,
        }
        body.update(self.options)

        headers = {"Content-Type": "application/json"}
        api_key = self._api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        request = urllib.request.Request(
            f"{self.endpoint}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                response_body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            details = error.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"chat completion failed ({error.code}): {details or error.reason}"
            ) from error

        try:
            choice = response_body["choices"][0]
            content = choice["message"].get("content")
            if content is None:
                content = choice.get("text", "")
            return str(content or "")
        except (KeyError, IndexError, TypeError) as error:
            raise RuntimeError(f"unexpected chat completion response: {response_body!r}") from error
