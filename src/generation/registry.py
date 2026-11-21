"""
Pluggable LLM backend registry.
Supports local Qwen generation now and external API models in the future.
"""

from typing import Protocol


class LLMBackend(Protocol):
    """Interface implemented by all local and remote LLM generators."""

    def generate_answer(self, query: str, context: str) -> str:
        """Generate a grounded answer from query and retrieved context."""
        ...


class LLMRegistry:
    """Lazily instantiates and caches configured LLM backends."""

    def __init__(self, default_model_id: str) -> None:
        self._default_model_id = default_model_id
        self._instances: dict[str, LLMBackend] = {}

    def list_models(self) -> list[dict[str, str]]:
        """Return available model descriptors for the API and web UI."""
        return [
            {
                "id": "local",
                "label": f"Local ({self._default_model_id})",
            }
        ]

    def get_backend(self, model_key: str) -> LLMBackend:
        """Return a cached LLM backend for model_key, or raise ValueError."""
        key = model_key.strip() or "local"
        if key in self._instances:
            return self._instances[key]

        if key in {"local", self._default_model_id}:
            from src.generation.generator import LocalGenerator

            backend: LLMBackend = LocalGenerator(
                model_id=self._default_model_id
            )
            self._instances["local"] = backend
            return backend

        raise ValueError(f"Unsupported model backend: '{model_key}'.")
