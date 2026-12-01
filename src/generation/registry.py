"""
Pluggable LLM backend registry with tiered fallback support.
Cascades across Gemini API tiers before falling back to the local LLM.
"""

import sys
from typing import Protocol

from src.config import ConfigManager


class LLMBackend(Protocol):
    """Interface implemented by all local and remote LLM generators."""

    def generate_answer(
        self,
        query: str,
        context: str,
        verbose: bool = False,
    ) -> str:
        """Generate a grounded answer from query and retrieved context."""
        ...


class LLMRegistry:
    """Lazily instantiates, caches, and cascades across LLM backends."""

    def __init__(
        self,
        default_model_id: str,
        cfg: ConfigManager | None = None,
    ) -> None:
        self._default_model_id = default_model_id
        self._cfg = cfg
        self._instances: dict[str, LLMBackend] = {}

    def list_models(self) -> list[dict[str, str]]:
        """Return available model descriptors for the API and web UI."""

        return [
            {
                "id": "gemini-3.8-flash",
                "label": "Gemini 3.8 Flash (API)",
            },
            {
                "id": "gemini-3.6-flash",
                "label": "Gemini 3.6 Flash (API)",
            },
            {
                "id": "gemini-3.5-flash-lite",
                "label": "Gemini 3.5 Flash-Lite (API)",
            },
            {
                "id": "local",
                "label": f"Local ({self._default_model_id})",
            },
        ]

    def get_backend(self, model_key: str) -> LLMBackend:
        """Return a cached LLM backend for model_key, or raise ValueError."""

        key = model_key.strip() or "local"
        if key in self._instances:
            return self._instances[key]

        if key in {"local", self._default_model_id}:
            from src.generation.generator import LocalGenerator

            if self._cfg is not None:
                backend: LLMBackend = LocalGenerator(
                    model_id=self._default_model_id,
                    max_new_tokens=int(self._cfg.get("max_new_tokens")),
                    temperature=float(self._cfg.get("temperature")),
                    device_map=str(self._cfg.get("device_map")),
                    dtype=str(self._cfg.get("dtype")),
                )
            else:
                backend = LocalGenerator(model_id=self._default_model_id)
            self._instances["local"] = backend
            return backend

        if key.startswith("gemini-"):
            from src.generation.gemini_generator import GeminiGenerator

            gem_backend: LLMBackend = GeminiGenerator(model_id=key)
            self._instances[key] = gem_backend
            return gem_backend

        raise ValueError(f"Unsupported model backend: '{model_key}'.")

    def _build_fallback_chain(self, primary: str) -> list[str]:
        """Build ordered list of tiers ending with the local LLM."""

        key = primary.strip() or "local"

        if key in {"local", self._default_model_id}:
            return ["local"]

        supported_gemini_models = {
            "gemini-3.8-flash",
            "gemini-3.6-flash",
            "gemini-3.5-flash-lite"
        }

        # Undefined models clamped to Qwen
        if key not in supported_gemini_models:
            print(
                f"Warning: Model '{key}' is undefined. "
                f"\nClamping to default model.",
                file=sys.stderr,
            )
            return ["local"]

        default_tiers = [
            "gemini-3.8-flash",
            "gemini-3.6-flash",
            "gemini-3.5-flash-lite",
            "local",
        ]

        chain = [key]
        for tier in default_tiers:
            if tier not in chain:
                chain.append(tier)

        return chain

    def generate_with_fallback(
        self,
        model_key: str,
        query: str,
        context: str,
        verbose: bool = False,
    ) -> tuple[str, str]:
        """
        Try primary model, warning and clamping to the next tier on failure,
        all the way down to the local LLM.
        Returns (answer_text, used_model_key).
        """

        chain = self._build_fallback_chain(model_key)
        last_err: Exception | None = None

        for idx, tier in enumerate(chain):
            try:
                backend = self.get_backend(tier)
                answer = backend.generate_answer(
                    query, context, verbose=verbose
                )
                return answer, tier

            except Exception as err:
                last_err = err
                if idx < len(chain) - 1:
                    next_tier = chain[idx + 1]
                    print(
                        f"Warning: Tier '{tier}' is unavailable ({err}). "
                        f"\n\nClamping to '{next_tier}'...",
                        file=sys.stderr,
                    )

        raise RuntimeError(f"All model tiers failed. Last error: {last_err}")
