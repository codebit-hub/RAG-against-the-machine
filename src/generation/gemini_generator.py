"""
Gemini API LLM backend for grounded RAG answer generation.
Reads GEMINI_API_KEY from the environment using the google-genai SDK.
"""

import os
import random
import time
from pathlib import Path
from google import genai
from google.genai import types


class GeminiGeneratorError(Exception):
    """Raised when Gemini API configuration or generation fails."""


def _read_key_from_dotenv(env_path: Path) -> str:
    """Read GEMINI_API_KEY from a local .env file if present."""

    if not env_path.is_file():
        return ""

    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if line.startswith("GEMINI_API_KEY="):
                return line.split("=", 1)[1].strip().strip("\"'")
    except OSError:
        return ""

    return ""


class GeminiGenerator:
    """Generates grounded answers using Google's Gemini API."""

    def __init__(self, model_id: str = "gemini-3.8-flash") -> None:
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()

        if not api_key:
            api_key = _read_key_from_dotenv(Path(".env"))

        if not api_key:
            raise GeminiGeneratorError(
                "GEMINI_API_KEY environment variable is not set."
            )

        self.model_id = model_id

        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=30_000),
        )

    @staticmethod
    def _extract_verbose_text(response: object) -> str:
        """Format thought summaries and final answer from a Gemini reply."""

        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            return ""

        content = getattr(candidates[0], "content", None)
        parts = getattr(content, "parts", None) or []

        thoughts: list[str] = []
        answers: list[str] = []

        for part in parts:
            part_text = getattr(part, "text", None)
            if not part_text:
                continue
            if getattr(part, "thought", False):
                thoughts.append(str(part_text).strip())
            else:
                answers.append(str(part_text).strip())

        answer_str = "\n".join(answers).strip()

        if thoughts:
            thought_str = "\n".join(thoughts).strip()
            return f"[Reasoning]\n{thought_str}\n\n[Answer]\n{answer_str}"
        return answer_str

    @staticmethod
    def _is_retryable(err: Exception) -> bool:
        """Return True for transient server/rate-limit errors."""
        msg = str(err)
        return any(
            code in msg
            for code in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED")
        )

    def generate_answer(
        self,
        query: str,
        context: str,
        verbose: bool = False,
    ) -> str:
        """Generate a grounded answer strictly from the provided context."""

        system_instruction = (
            "You are a precise technical assistant. Answer the user's "
            "question using ONLY the provided context. If the answer is "
            "not in the context, reply: 'I cannot answer this based on "
            "the provided context.' Cite relevant file paths when helpful."
        )

        prompt = f"Context:\n{context}\n\nQuestion:\n{query}"

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.LOW,
                include_thoughts=verbose,
            ),
        )

        max_attempts = 3
        response: object = None
        for attempt in range(1, max_attempts + 1):
            try:
                response = self._client.models.generate_content(
                    model=self.model_id,
                    contents=prompt,
                    config=config,
                )
                break
            except Exception as err:
                if attempt < max_attempts and self._is_retryable(err):
                    delay = (1.5 * (2 ** (attempt - 1))) + random.uniform(
                        0.0, 0.5
                    )
                    time.sleep(delay)
                    continue
                raise GeminiGeneratorError(
                    f"Gemini API request failed: {err}"
                ) from None

        if verbose:
            verbose_text = self._extract_verbose_text(response)
            if verbose_text:
                return verbose_text

        text = getattr(response, "text", None)
        if not text:
            return "I cannot answer this based on the provided context."

        return str(text).strip()
