"""
BM25 search execution and ranking engine.
    Edge cases:
    Corrupted index zero-division due to manual json tempering
    k1 and b values validation
    Index loading failers
    
"""

from pathlib import Path

from src.indexing.tokenizer import tokenize
from src.indexing.idf import BM25Index


def search_bm25(
        query: str,
        index: BM25Index,
        top_k: int = 5,
        k1: float = 1.5,
        b: float = 0.75
) -> list[tuple[str, float]]:
    """Executes a BM25 query against loaded index."""

    query_tokens: list[str] = tokenize(query)
    scores: dict[str, float] = {}

    for token in query_tokens:
        if token not in index.inverted_index:
            continue

        idf = index.idf[token]
        token_postings = index.inverted_index[token]

        for chunk_id, tf in token_postings.items():
            doc_len = index.doc_lengths[chunk_id]

            # BM25 TF normalization match: saturation & length
            tf_numerator = tf * (k1 + 1.0)
            length_penalty = 1.0 - b + b * (doc_len / index.avgdl)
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

    if not index_path.exists():
        print("Error: Index not found. Run indexer.py first.")
        return

    print(f"Loading index from {index_path}...")

    index = BM25Index.load(index_path)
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
            metadata = index.chunk_metadata[chunk_id]
            file_path = metadata["file_path"]
            char_start = metadata["first_character_index"]
            char_end = metadata["last_character_index"]

            print(
                f"{rank}, "
                f"[Score: {score:.4f}] "
                f"{file_path} "
                f"(Chars: {char_start}-{char_end})"
            )


if __name__ == "__main__":
    main()
