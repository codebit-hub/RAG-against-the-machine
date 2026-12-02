"""
Internal Document Frequency calculation for each tokenized term:
    Initiates data aggregation dicts
    def add_chunk():
        Receives chunk
        Collects chunk_metadata
        Tokenizes text
        Collects token lengths into doc_lengths
        Store into inverted_index under token, chunk_1: frequency
    def remove_file() removes old/deleted chunks from IDF index
    def build(): IDF
        Calculate avegl
            total_len: Count total number of all tokens
            num_docs: Count total number of docs
            Divide total_len/num_docs
    def save(): Serialization
        Check the writing directory exists
        Aggregate all inputs into 'data' dict
        Dump 'data' into the path
    @classmethod
    def load():
        Reads from JSON file
        Creates BM25Index instance and assigns to its dicts
            data from loaded JSON
"""

import json
import math
from pathlib import Path
from typing import Any
from pydantic import BaseModel, ValidationError, ConfigDict

from src.indexing.tokenizer import tokenize


class IndexSchema(BaseModel):
    """Strict runtime validation of JSON index payload."""

    model_config = ConfigDict(extra="forbid")
    doc_lengths: dict[str, int]
    inverted_index: dict[str, dict[str, int]]
    chunk_metadata: dict[str, dict[str, str | int]]
    idf: dict[str, float]
    avgdl: float


class IndexCorruptionError(Exception):
    """Custom exception raised when index JSON fails schema validation."""
    pass


class BM25Index:
    """
    Inverted index based on Okapi BM25 ranking function.
    Maintains token frequencies and maps them to chunk metadata.
    """

    def __init__(self) -> None:
        """Initiates BM25 data aggrigation dicts """

        # chunk_id: number of tokens in that chunk
        self.doc_lengths: dict[str, int] = {}

        # 'token': {chunk_1: count}
        self.inverted_index: dict[str, dict[str, int]] = {}

        # Inverse Document Freqency (IDF) score
        # 'chunk_1': float
        self.idf: dict[str, float] = {}

        # MinimalSource metadata for retrieval
        # 'chunk_1': {'file_path': 'file_path', 'first_idx': 0}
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
            "first_character_index": start_idx,
            "last_character_index": end_idx,
            "file_path": file_path
        }

        tokens = tokenize(text)
        self.doc_lengths[chunk_id] = len(tokens)

        for token in tokens:
            if token not in self.inverted_index:
                self.inverted_index[token] = {}
            if chunk_id not in self.inverted_index[token]:
                self.inverted_index[token][chunk_id] = 0
            self.inverted_index[token][chunk_id] += 1

    def remove_file(self, file_path: str) -> int:
        """Remove all chunks belonging to file_path for incremental updates."""

        # Obtains chunk_id from chunk_metadata based on file path
        stale_ids = [
            cid
            for cid, meta in self.chunk_metadata.items()
            if meta.get("file_path") == file_path
        ]
        if not stale_ids:
            return 0

        # Removes duplicates from the list by converting it to set
        stale_set = set(stale_ids)

        # Removes chunk_id from metadata and doc_length
        for cid in stale_ids:
            self.chunk_metadata.pop(cid, None)
            self.doc_lengths.pop(cid, None)

        # Removes old chunk TF from inverted index.
        # If a term is left without chunks, adds it to empty_terms for removal
        empty_terms: list[str] = []
        for term, postings in self.inverted_index.items():
            for cid in stale_set:
                postings.pop(cid, None)
            if not postings:
                empty_terms.append(term)

        # Remove empty terms from IDF index
        for term in empty_terms:
            self.inverted_index.pop(term, None)

        return len(stale_ids)

    def build(self) -> None:
        """Calculates IDF for all tokens."""

        self.idf.clear()

        # Calculate avgdl
        total_len = sum(self.doc_lengths.values())

        num_docs = len(self.doc_lengths)
        if num_docs == 0:
            return

        # Clamps to 1 if corpus empty: division by 0
        self.avgdl = max(total_len / num_docs, 1.0)

        # Count found chunks with the term and calculate IDF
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

        # Atomic Write Fix: Dump to a temporary file first, then overwrite
        # FIX: Use compact JSON without indent=4 to cut index size & load time.
        temp_path = path.with_suffix(".tmp")
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, separators=(",", ":"))
        temp_path.replace(path)

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        """Deserialize and reconstruct index from JSON file."""

        with open(path, "r", encoding="utf-8") as f:
            raw_data: dict[str, Any] = json.load(f)

        # Type validation, raises ValidationError
        try:
            # Validates loaded data against IndexSchema(BaseModel)
            validated_data = IndexSchema(**raw_data)

        except ValidationError as err:
            # Parse raw error list into readable diagnostics
            # print(f"err: {err}.\nerr.erros(): {err.errors()}")
            error_details = []
            for e in err.errors():
                field_path = " -> ".join(str(key) for key in e["loc"])
                error_details.append(f"- Field '{field_path}': {e['msg']}.")
            custom_msg = (
                "The index file is structurally corrupted or outdated.\n"
                "Validation failures:\n" + "\n".join(error_details)
            )

            # Raise our custom exception and swallow Pydantic traceback
            raise IndexCorruptionError(custom_msg) from None

        index = cls()
        index.doc_lengths = validated_data.doc_lengths
        index.inverted_index = validated_data.inverted_index
        index.chunk_metadata = validated_data.chunk_metadata
        index.idf = validated_data.idf
        index.avgdl = validated_data.avgdl

        return index


def main() -> None:
    """IDF Testing"""

    print("--- Testing IDF ---")

    index = BM25Index()

    # Simulate adding chunks
    index.add_chunk(
        chunk_id="chunk_1",
        text="apple OpenAI compatible server logic.",
        start_idx=0,
        end_idx=30,
        file_path="src/openai.py"
    )

    index.add_chunk(
        chunk_id="chunk_2",
        text="apple The server handles requests.",
        start_idx=0,
        end_idx=26,
        file_path="src/server.py"
    )

    index.add_chunk(
        chunk_id="chunk_3",
        text="apple apple apple apple apple apple apple",
        start_idx=0,
        end_idx=17,
        file_path="src/apple.py"
    )

    index.add_chunk(
        chunk_id="chunk_4",
        text="banana",
        start_idx=0,
        end_idx=17,
        file_path="src/ananas.py"
    )

    index.add_chunk(
        chunk_id="chunk_5",
        text="fruit",
        start_idx=0,
        end_idx=9,
        file_path="src/ananas.py"
    )

    index.build()

    print(f"Average Doc Length: {index.avgdl}")
    print(f"IDF for 'openai': {index.idf.get('openai', 0.0):.4f}")
    print(f"IDF for 'server': {index.idf.get('server', 0.0):.4f}")
    print(f"IDF for 'apple': {index.idf.get('apple', 0.0):.4f}")
    print(f"IDF for 'banana': {index.idf.get('banana', 0.0):.4f}")
    print("(Notice 'server' has a lower IDF because it appears in both)")

    assert index.idf["apple"] < index.idf["banana"]

    print("\n--- Testing Serialization ---")
    test_path = Path("data/processed/test_index.json")
    index.save(test_path)

    loaded_index = BM25Index.load(test_path)
    print(f"Loaded Average Doc Length: {loaded_index.avgdl}")

    # test_path.unlink()
    # test_path.parent.rmdir()


if __name__ == "__main__":
    main()
