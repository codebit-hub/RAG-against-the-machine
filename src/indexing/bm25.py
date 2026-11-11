"""
Aggregator of input data for BM25 lexical indexing
    Performs code-aware tokenizing of input chunks
        Preserve all source text
        Replace all text which is not (alphanums + apostrophes) by spaces
        Remove formatting '' in strings


"""

import regex as re
import unicodedata
import json
import math
from pathlib import Path
from typing import Any


def normalize_for_search(s: str) -> str:
    """Diacritic folding strips accents and converts into lowercase."""

    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))

    return s.casefold()


def tokenize(text: str) -> list[str]:
    """
    Code-aware and multilingual tokenizer.
    Splits identifiers and folds diacritics for robust exact-matching.
    """

    # Prevent Tokenization Asymentry: OpenAI -> openai and open ai
    # \w: (letter+numbers+_) OR _ replace by ' '
    # Preserve alphanum and apostroph, replace rest with ' ', split()
    blocks = re.sub(r"[^\w']|_", " ", text).split()

    tokens: list[str] = []

    for block in blocks:
        # Strip beginning and ending string apostrophes ('key')
        block = block.strip("'")
        if not block:
            continue

        # Add full block as it is with camelCase words
        tokens.append(normalize_for_search(block))

        # Handle acronyms before camelCase (e.g., JSONПарсер -> JSON Парсер)
        # \p{Lu} = Unicode Uppercase, \p{Ll} = Unicode Lowercase
        spaced: str = re.sub(r"(\p{Lu}+)(\p{Lu}\p{Ll})", r"\1 \2", block)

        # camelCase split (e.g., мойДом -> мой Дом)
        spaced: str = re.sub(r"(\p{Ll})(\p{Lu})", r"\1 \2", spaced)

        sub_tokens = spaced.split()

        # if the block contained camelCase, add those pieces
        if len(sub_tokens) > 1:
            for sub in sub_tokens:
                tokens.append(normalize_for_search(sub))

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

    print("--- 1. Testing Tokenizer Comprehensively ---")
    raw_code1 = ""
    raw_code2 = "foo2bar"
    raw_code3 = "myVariableName"
    raw_code4 = "__snake_case____"
    raw_code5 = "foo.bar/baz-dash+plus"
    raw_code6 = "XMLHttpRequest"
    raw_code7 = "JSONParser"
    raw_code8 = "fooBARBaz"
    raw_code9 = "can't"
    raw_code10 = "naïve café"
    raw_code11 = "version2Parser"
    raw_code12 = "🙂 emoji"
    raw_code13 = "téjčŠkodíář"

    raw_code14 = ""
    raw_code15 = "šúúú2kůň"
    raw_code16 = "můjHezkýKůň"
    raw_code17 = "__můj_kůň____"
    raw_code18 = "mujkun.bar/můj-kůň+plus"
    raw_code19 = "XMLHttpRequest"
    raw_code20 = "JSONПарсер"
    raw_code21 = "мойБАРБаз"
    raw_code22 = "can't"
    raw_code23 = "naïve café"
    raw_code24 = "УжасMůjKůň"
    raw_code25 = "🙂 emoji"
    raw_code26 = "классныйДом_ГдеТвой_МОЙДом"

    tokens1 = tokenize(raw_code1)
    tokens2 = tokenize(raw_code2)
    tokens3 = tokenize(raw_code3)
    tokens4 = tokenize(raw_code4)
    tokens5 = tokenize(raw_code5)
    tokens6 = tokenize(raw_code6)
    tokens7 = tokenize(raw_code7)
    tokens8 = tokenize(raw_code8)
    tokens9 = tokenize(raw_code9)
    tokens10 = tokenize(raw_code10)
    tokens11 = tokenize(raw_code11)
    tokens12 = tokenize(raw_code12)
    tokens13 = tokenize(raw_code13)

    tokens14 = tokenize(raw_code14)
    tokens15 = tokenize(raw_code15)
    tokens16 = tokenize(raw_code16)
    tokens17 = tokenize(raw_code17)
    tokens18 = tokenize(raw_code18)
    tokens19 = tokenize(raw_code19)
    tokens20 = tokenize(raw_code20)
    tokens21 = tokenize(raw_code21)
    tokens22 = tokenize(raw_code22)
    tokens23 = tokenize(raw_code23)
    tokens24 = tokenize(raw_code24)
    tokens25 = tokenize(raw_code25)
    tokens26 = tokenize(raw_code26)

    print(f"tokens1: {raw_code1} -> {tokens1}")
    print(f"tokens2: {raw_code2} -> {tokens2}")
    print(f"tokens3: {raw_code3} -> {tokens3}")
    print(f"tokens4: {raw_code4} -> {tokens4}")
    print(f"tokens5: {raw_code5} -> {tokens5}")
    print(f"tokens6: {raw_code6} -> {tokens6}")
    print(f"tokens7: {raw_code7} -> {tokens7}")
    print(f"tokens8: {raw_code8} -> {tokens8}")
    print(f"tokens9: {raw_code9} -> {tokens9}")
    print(f"tokens10: {raw_code10} -> {tokens10}")
    print(f"tokens11: {raw_code11} -> {tokens11}")
    print(f"tokens12: {raw_code12} -> {tokens12}")
    print(f"tokens13: {raw_code13} -> {tokens13}\n")

    print(f"tokens14: {raw_code14} -> {tokens14}")
    print(f"tokens15: {raw_code15} -> {tokens15}")
    print(f"tokens16: {raw_code16} -> {tokens16}")
    print(f"tokens17: {raw_code17} -> {tokens17}")
    print(f"tokens18: {raw_code18} -> {tokens18}")
    print(f"tokens19: {raw_code19} -> {tokens19}")
    print(f"tokens20: {raw_code20} -> {tokens20}")
    print(f"tokens21: {raw_code21} -> {tokens21}")
    print(f"tokens22: {raw_code22} -> {tokens22}")
    print(f"tokens23: {raw_code23} -> {tokens23}")
    print(f"tokens24: {raw_code24} -> {tokens24}")
    print(f"tokens25: {raw_code25} -> {tokens25}")
    print(f"tokens26: {raw_code26} -> {tokens26}")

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
