"""
Aggregator of input data for BM25 lexical indexing
    Performs code-aware tokenizing of input chunks
"""

import re
import unicodedata
import json
import math
from pathlib import Path
# from typing import Any, cast
from typing import Any


def tokenize(text: str) -> list[str]:
    """
    Tokenizer. Splits camelCase, snake_case and non-alpha boundaries.
    Maximizes exact-match recall for code identifiers.
    """

    # Normalize diacritics: café -> cafe
    normalized = unicodedata.normalize("NFKD", text)
    ascii_text = normalized.encode("ASCII", "ignore").decode("utf-8")

    # Prevent Tokenization Asymentry: OpenAI -> openai and open ai
    # Preserve alphanum and apostroph, replace rest with ' ', split()
    blocks = re.sub(r"[^a-zA-Z0-9']", " ", ascii_text).split()

    tokens: list[str] = []

    for block in blocks:
        # Strip stray formatting apostrophes (py strings)
        clean_block = block.strip("'").lower()
        if not clean_block:
            continue

        # Add full block as it is with camelCase words
        tokens.append(clean_block)

        # Handle acronyms before camelCase (JSONParser)
        spaced: str = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", block)

        # camelCase split
        # Find aB matches groups in text and insert space in between
        spaced: str = re.sub(r"([a-z])([A-Z])", r"\1 \2", spaced)

        sub_tokens = spaced.lower().split()

        # if the block contained camelCase, add those pieces
        if len(sub_tokens) > 1:
            tokens.extend(sub_tokens)

    return tokens


class BM25Index:
    """
    Inverted index based on Okapi BM25 ranking function.
    Maintains token frequencies and maps them to chunk metadata.
    """

    def __init__(self) -> None:
        """Initiates BM25 dicts """

        # chunk_id -> number of tokens in that chunk
        self.doc_lengths: dict[str, int] = {}

        # chunk_id: Term Frequency (TF) in chunk
        self.inverted_index: dict[str, dict[str, int]] = {}

        # Inverse Document Freqency (IDF) score
        self.idf: dict[str, float] = {}

        # MinimalSource metadata for retrieval
        self.chunk_metadata: dict[str, dict[str, str | int]] = {}

        # Average document length across the entire corpus
        self.avgdl: float = 0.0

    def add_chunk(
        self,
        chunk_id: str,
        text: str,
        start_idx: int,
        end_idx: int,
        file_path: str
    ) -> None:
        """Processes a chunk and adds its tokens to inverted index."""

        self.chunk_metadata[chunk_id] = {
            "file_path": file_path,
            "first_character_index": start_idx,
            "last_character_index": end_idx
        }

        tokens = tokenize(text)
        self.doc_lengths[chunk_id] = len(tokens)

        for token in tokens:
            if token not in self.inverted_index:
                self.inverted_index[token] = {}
            if chunk_id not in self.inverted_index[token]:
                self.inverted_index[token][chunk_id] = 0
            self.inverted_index[token][chunk_id] += 1

    def build(self) -> None:
        """Calculates IDF for all tokens."""

        num_docs = len(self.doc_lengths)

        if num_docs == 0:
            return

        total_len = sum(self.doc_lengths.values())
        self.avgdl = total_len / num_docs

        for term, docs in self.inverted_index.items():
            doc_freq = len(docs)

            # BM25 IDF
            # Add 1.0 ensures IDF is never negative for common words
            numerator = num_docs - doc_freq + 0.5
            denominator = doc_freq + 0.5
            idf_val = math.log(1.0 + numerator / denominator)

            self.idf[term] = idf_val

    def save(self, path: Path) -> None:
        """Serialize the index to a JSON file."""

        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "doc_lengths": self.doc_lengths,
            "inverted_index": self.inverted_index,
            "chunk_metadata": self.chunk_metadata,
            "idf": self.idf,
            "avgdl": self.avgdl,
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        """Deserialize and reconstruct index from JSON file."""

        with open(path, "r", encoding="utf-8") as f:
            # cast prevents mypy from complaining about unknown JSON types
            # data = cast(dict[str, Any], json.load(f))
            data: dict[str, Any] = json.load(f)

        index = cls()
        index.doc_lengths = data.get("doc_lengths", {})
        index.inverted_index = data.get("inverted_index", {})
        index.chunk_metadata = data.get("chunk_metadata", {})
        index.idf = data.get("idf", {})
        index.avgdl = data.get("avgdl", 0.0)

        return index


def main() -> None:
    """Tests tokenizer and BM25 indexing."""

    print("--- 1. Testing Code-Aware Tokenizer ---")
    raw_code = "def OpenAI_compatibleServer():"
    tokens = tokenize(raw_code)
    print(f"Raw: {raw_code}")
    print(f"Tokens: {tokens}")
    if "compatible" in tokens and "server" in tokens:
        print("Success: snake_case and camelCase split.")

    print("--- 2. Testing BM25 ---")

    index = BM25Index()

    # Simulate adding chunks
    index.add_chunk(
        chunk_id="chunk_1",
        text="OpenAI compatible server logic.",
        file_path="src/openai.py",
        start_idx=0,
        end_idx=30
    )

    index.add_chunk(
        chunk_id="chunk_2",
        text="The server handles requests.",
        file_path="src/server.py",
        start_idx=10,
        end_idx=38
    )

    index.build()

    print(f"Average Doc Length: {index.avgdl}")
    print(f"IDF for 'openai': {index.idf.get('openai', 0.0):.4f}")
    print(f"IDF for 'server': {index.idf.get('server', 0.0):.4f}")
    print("(Notice 'server' has a lower IDF because it appears in both)\n")

    print("--- 3. Testing Serialization ---")
    test_path = Path("data/processed/test_index.json")
    index.save(test_path)

    loaded_index = BM25Index.load(test_path)
    print(f"Loaded Average Doc Length: {loaded_index.avgdl}")

    # test_path.unlink()
    # test_path.parent.rmdir()


if __name__ == "__main__":
    main()
