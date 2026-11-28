"""
Lightweight domain-specific query expansion for vLLM documentation
and codebase retrieval.
"""

import re


class QueryExpander:
    """Expands technical abbreviations and synonyms for better recall."""

    def __init__(self) -> None:
        self._synonyms: dict[str, list[str]] = {
            "oai": ["openai"],
            "openai": ["api", "server"],
            "tp": ["tensor", "parallel"],
            "pp": ["pipeline", "parallel"],
            "dp": ["data", "parallel"],
            "kv": ["key", "value", "cache"],
            "lora": ["low", "rank", "adapter"],
            "oom": ["out", "of", "memory"],
            "gpu": ["cuda", "device"],
            "fp8": ["float8", "quantization"],
            "awq": ["quantization"],
            "gptq": ["quantization"],
            "gguf": ["quantization"],
            "speculative": ["draft", "decoding"],
            "multimodal": ["vision", "image"],
            "distributed": ["ray", "multiprocess"],
            "prefix": ["caching", "automatic"],
            "chunked": ["prefill"],
            "entrypoint": ["cli", "serve"],
        }

    def expand(self, query: str) -> str:
        """
        Append domain synonyms for recognized terms in query.
        Expanded query string with non-duplicate synonyms appended.
        """

        if not query or not query.strip():
            return query

        # Finds all words in query and lowers()
        words = re.findall(r"[A-Za-z0-9_]+", query.lower())

        # Removes all dublicates from words and creates set for matching
        existing = set(words)

        additions: list[str] = []

        for word in words:
            for syn in self._synonyms.get(word, []):
                if syn not in existing and syn not in additions:
                    additions.append(syn)

        if not additions:
            return query

        return f"{query} {' '.join(additions)}"


def main() -> None:
    """Standalone smoke test for QueryExpander."""
    expander = QueryExpander()
    sample = "How to enable tp and kv cache with oai server?"
    print(f"Original: {sample}")
    print(f"Expanded: {expander.expand(sample)}")


if __name__ == "__main__":
    main()
