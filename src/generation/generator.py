"""
LLM initialization and response generation engine.
"""

import os
import re
import sys
from typing import Any
from transformers import pipeline

from src.generation.prompts import format_rag_prompt


class LocalGenerator:
    """Loads offline LLM and generates grounded answers."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-0.6B",
        max_new_tokens: int = 512,
        temperature: float = 0.1,
        device_map: str = "auto",
        dtype: str = "auto",
    ) -> None:
        """Initializes LLM, using ../cache directory."""

        self.max_new_tokens = max(1, int(max_new_tokens))
        self.temperature = max(0.0, min(1.0, float(temperature)))

        # Load hf_home path
        hf_cache = os.environ.get("HF_HOME", "Default System Cache")
        print(f"\nLoading {model_id} via cache: {hf_cache}...")

        self.pipeline: Any = pipeline(
            "text-generation",  # e.g. "translation", "sentiment-analysis"
            model=model_id,     # Qwen, Llama, Deepseek
            device_map=device_map,  # GPU or CPU for processing
            dtype=dtype         # numeric precision
        )

    def generate_answer(
        self,
        query: str,
        context: str,
        verbose: bool = False,
    ) -> str:
        """Feeds formatted context and query to LLM."""

        # Prepare formatted messages: query + context
        message = format_rag_prompt(query, context)

        # Generate output
        output = self.pipeline(
            message,             # sys+context+query
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            do_sample=self.temperature > 0.0,
        )

        # output =
        # [
        #   {
        #     "generated_text":
        #       [
        #        {"role": "system", "content": "sys instructions + context"},
        #        {"role": "user", "content": "user's query"},
        #        {"role": "assistant", "content": "generated LLM's answer"}
        #       ]
        #   }
        # ]

        raw_output = str(output[0]["generated_text"][-1]["content"])

        # Option for full answer
        if verbose:
            return raw_output.strip()

        # Option for clean final answer only.
        # If <think> was opened without a closing </think>, reasoning was
        # truncated by max_new_tokens and no final answer was produced.
        if "<think>" in raw_output and "</think>" not in raw_output:
            cleaned_output = ""
        else:
            # Strip off <think> block for strict output
            cleaned_output = re.sub(
                r"<think>.*?</think>\n*", "", raw_output, flags=re.DOTALL
            ).strip()

        if not cleaned_output:
            print(
                f"Warning: Generation reached max_new_tokens "
                f"({self.max_new_tokens}) before producing a final answer. "
                "Increase 'max_new_tokens' in config.json or try a "
                "different model.",
                file=sys.stderr,
            )
            return (
                "Unable to complete the answer within the output token limit "
                f"(max_new_tokens={self.max_new_tokens}). Please increase "
                "'max_new_tokens' in config.json or try a different model."
            )

        return cleaned_output
        # return raw_output


def main() -> None:
    """Tests LLM loading and generation."""

    generator = LocalGenerator()

    mock_context = (
        "--- File: main.py ---\n"
        "def hello_world():\n"
        "    print('Hello from the context!')\n"
    )

    query = "What does the hello_world function do?"

    print("\n--- Generating Answer ---")
    answer = generator.generate_answer(query, mock_context)

    print("\n--- Final Output ---")
    print(answer)


if __name__ == "__main__":
    main()
