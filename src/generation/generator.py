"""
LLM initialization and response generation engine.
    Retrieves HF_HOME path from os.environ and prints it out for validation.
    Sets pipeline object API: task type, model, mapping, precision settings.
        This instantiates pipline and loads chosen LLM model to preset path.
    Formats a question + context into a prompt.
    Asks LLM to generate answer.
    Prints the final answer.
    Edge cases:
    "Depleted Token Budget due to Chain-of-Thought Leakage"
        LLM hallucinated in loops, ran out of tokens, cut off answer.
        Fix:
            Increase max_new_token to 512, allowing sufficient reasoning.
            Remove <think></think> tags by regex
    "Chatting fillers" e.g. "Based on ....", do ...."
        Fix: Extremely precise instructions.
"""

import os
import re
from typing import Any
from transformers import pipeline

from src.generation.prompts import format_rag_prompt


class LocalGenerator:
    """Loads offline LLM and generates grounded answers."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-0.6B"
    ) -> None:
        """Initializes LLM, using ../cache directory."""

        # Load hf_home path
        hf_cache = os.environ.get("HF_HOME", "Default System Cache")
        print(f"Loading {model_id} via cache: {hf_cache}...")

        self.pipeline: Any = pipeline(
            "text-generation",  # e.g. "translation", "sentiment-analysis"
            model=model_id,     # Qwen, Llama, Deepseek
            device_map="auto",  # GPU or CPU for processing
            dtype="auto"        # numeric precision
        )

    def generate_answer(
            self,
            question: str,
            context: str
    ) -> str:
        """Feeds formatted context and question to LLM."""

        # Prepare formatted messages: question + context
        message = format_rag_prompt(question, context)

        # Generate output
        output = self.pipeline(
            message,             # sys+context+question
            max_new_tokens=512,   # max output length
            temperature=0.1,      # probable / deterministic
            do_sample=True        # sampling, instead of top_k token
        )

        # output =
        # [
        #   {
        #     "generated_text":
        #       [
        #        {"role": "system", "content": "sys instructions + context"},
        #        {"role": "user", "content": "user's question"},
        #        {"role": "assistant", "content": "generated LLM's answer"}
        #       ]
        #   }
        # ]

        raw_output = str(output[0]["generated_text"][-1]["content"])

        # Strip off <think> block for strict output
        cleaned_output = re.sub(
            r"<think>.*?</think>\n*", "", raw_output, flags=re.DOTALL
        )

        return cleaned_output.strip()
        # return raw_output


def main() -> None:
    """Tests LLM loading and generation."""

    generator = LocalGenerator()

    mock_context = (
        "--- File: main.py ---\n"
        "def hello_world():\n"
        "    print('Hello from the context!')\n"
    )

    question = "What does the hello_world function do?"

    print("\n--- Generating Answer ---")
    answer = generator.generate_answer(question, mock_context)

    print("\n--- Final Output ---")
    print(answer)


if __name__ == "__main__":
    main()
