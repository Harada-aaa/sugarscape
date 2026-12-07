"""LLM client adapters for the survival simulation."""

from __future__ import annotations

from ..config import LLMConfig
from .base import HeuristicMockClient, LLMClient, MockClient, ReplayClient
from .gemini import GeminiClient
from .ollama import OllamaClient
from .openai_compat import OpenAICompatClient

__all__ = [
    "LLMClient",
    "MockClient",
    "HeuristicMockClient",
    "ReplayClient",
    "GeminiClient",
    "OllamaClient",
    "OpenAICompatClient",
    "create_client",
]


def create_client(config: LLMConfig):
    backend = config.backend.lower()
    if backend in {"openai_compat", "openai", "vllm", "chat", "llm"}:
        return OpenAICompatClient(
            endpoint=config.endpoint,
            model=config.model,
            timeout=config.timeout,
            max_tokens=config.max_tokens,
            top_p=config.top_p,
            api_key_env=config.api_key_env,
            options=config.options,
            retries=config.retries,
        )
    if backend == "gemini":
        return GeminiClient(
            endpoint=config.endpoint,
            model=config.model,
            timeout=config.timeout,
            max_tokens=config.max_tokens,
            top_p=config.top_p,
            api_key_env=config.api_key_env or "GEMINI_API_KEY",
            options=config.options,
            retries=config.retries,
        )
    if backend == "ollama":
        return OllamaClient(
            endpoint=config.endpoint,
            model=config.model,
            timeout=config.timeout,
            max_tokens=config.max_tokens,
            top_p=config.top_p,
            options=config.options,
            retries=config.retries,
        )
    raise ValueError(f"unknown llm backend: {config.backend!r}")
