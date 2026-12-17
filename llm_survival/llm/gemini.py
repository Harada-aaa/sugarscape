"""Google Gemini generateContent client."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

from .base import call_with_retries


class GeminiClient:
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
        self.api_key_env = api_key_env or "GEMINI_API_KEY"
        self.options = dict(options or {})
        self.retries = retries

    def _api_key(self) -> str | None:
        return os.environ.get(self.api_key_env)

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        return call_with_retries(
            lambda: self._complete_once(system_prompt, user_prompt),
            self.retries,
        )

    def _complete_once(self, system_prompt: str, user_prompt: str) -> str:
        api_key = self._api_key()
        if not api_key:
            raise RuntimeError(f"{self.api_key_env} is not set")

        generation_config: dict[str, Any] = {
            "maxOutputTokens": self.max_tokens,
            "topP": self.top_p,
            "responseMimeType": "text/plain",
        }
        generation_config.update(self.options)
        body = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": generation_config,
        }
        request = urllib.request.Request(
            f"{self.endpoint}/models/{self.model}:generateContent",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                response_body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            details = error.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"Gemini request failed ({error.code}): {details or error.reason}"
            ) from error

        try:
            parts = response_body["candidates"][0]["content"]["parts"]
            return "".join(str(part.get("text", "")) for part in parts)
        except (KeyError, IndexError, TypeError) as error:
            raise RuntimeError(f"unexpected Gemini response: {response_body!r}") from error
