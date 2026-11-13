"""
BM25 search execution and ranking engine.
    Edge cases:
    Corrupted index zero-division due to manual json tempering
    k1 and b values validation
    Index loading failers

"""

import sys
import json
from pathlib import Path

from src.indexing.tokenizer import tokenize
from src.indexing.idf import BM25Index, IndexCorruptionError


def search_bm25(
        query: str,
        index: BM25Index,
        top_k: int = 5,
        k1: float = 1.5,
        b: float = 0.75
) -> list[tuple[str, float]]:
    """Executes a BM25 query against loaded index."""

    query_tokens: list[str] = tokenize(query)
    if not query_tokens:
        return []
    # Check: term saturation and doc length bounds
    k1 = max(0.0, k1)
    b = max(0.0, min(1.0, b))

    # Check: protecting against JSON tempering
    safe_avgdl = max(index.avgdl, 1.0)

    scores: dict[str, float] = {}

    for token in query_tokens:
        if token not in index.inverted_index:
            continue

        idf = index.idf[token]
        token_postings = index.inverted_index[token]

        for chunk_id, tf in token_postings.items():
            doc_len = index.doc_lengths.get(chunk_id, 1)

            # BM25 TF normalization match: saturation & length
            tf_numerator = tf * (k1 + 1.0)
            length_penalty = 1.0 - b + b * (doc_len / safe_avgdl)
            tf_denominator = tf + k1 * length_penalty

            term_score = idf * (tf_numerator / tf_denominator)

            # Accumulate scores for multi-word queries
            if chunk_id not in scores:
                scores[chunk_id] = 0.0
            scores[chunk_id] += term_score

    # Sort descending by score
    ranked_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    return ranked_results[:top_k]


def main() -> None:
    """Test retrieval engine against a mocked index."""

    index_path = Path("data/processed/bm25_index.json")

    # Check: Safe JSON loading, catching I/O and parsing errors
    try:
        print(f"Loading index from {index_path}...")
        index = BM25Index.load(index_path)
        
    except FileNotFoundError:
        print(
            f"Critical Error: Index not found at {index_path}.\n"
            "Run src.indexing.indexer first",
            file=sys.stderr
        )
        sys.exit(1)

    except json.JSONDecodeError as e:
        print(
            f"Critical Error: The file at '{index_path}' is not valid JSON."
            f"Syntax error at Line {e.lineno}, Column {e.colno}).",
            file=sys.stderr
        )
        sys.exit(1)

    except OSError as e:
        # e.strerror translates OS failure (e.g., "Permission denied")
        print(
            f"Critical Error: I/O failure when reading '{index_path}'. "
            f"({e.strerror})",
            file=sys.stderr
        )
        sys.exit(1)

    except IndexCorruptionError as e:
        print(f"Critical Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Index loaded. Total chunks: {len(index.doc_lengths)}")

    # Test queries based on our mock data
    queries = [
        "hello",
        "print",
        "missing_term"
    ]

    for query in queries:
        print(f"\n--- Searching for: '{query} ---")
        results = search_bm25(query, index)

        if not results:
            print("No results found.")
            continue

        for rank, (chunk_id, score) in enumerate(results, 1):
            metadata = index.chunk_metadata.get(chunk_id, {})
            file_path = metadata.get("file_path", "Unknown")
            char_start = metadata.get("first_character_index", 0)
            char_end = metadata.get("last_character_index", 0)

            print(
                f"{rank}, "
                f"[Score: {score:.4f}] "
                f"{file_path} "
                f"(Chars: {char_start}-{char_end})"
            )


if __name__ == "__main__":
    main()
