"""
BM25 search execution and ranking engine.
    Receives query and index.
    Tokenizes query.
    K1 saturation, b doc length, avgdl sanitation
    Scoring for loop for each token:
        Omit token not in inverted index - no match in corpus.
        Get IDF score for token from idf[token].
        For each chunk token is found in, compute token's BM25 contribution:
            Get chunk length doc_len from doc_length[chunk_id].
            Compute TF numerator and TF denominator & Length penalty
            Compute BM25 = term_score = (IDF * TF numerator / TF denominator)
            If a chunk not seen for this query, initialize it to 0 in scores.
            Add token's contribution to that chunk's total in scores[chunk_id]
        Sort scores reversely, in decending order
        Return best top_k sorted scores ranked_results[:top_k]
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
from src.indexing.indexer import build_index


def search_bm25(
        query: str,
        index: BM25Index,
        top_k: int = 5,
        k1: float = 1.5,
        b: float = 0.75
) -> list[tuple[str, float]]:
    """Executes a BM25 query against loaded index."""

    # Tokenize query
    query_tokens: list[str] = tokenize(query)
    if not query_tokens:
        return []

    # Check: term saturation and doc length bounds
    # Prevents negative term saturation.
    # Limits doc-length weighting to 0-1
    k1 = max(0.0, k1)
    b = max(0.0, min(1.0, b))

    # Check: protecting against JSON tempering
    safe_avgdl = max(index.avgdl, 1.0)

    scores: dict[str, float] = {}
    matched_terms: dict[str, set[str]] = {}

    for token in query_tokens:
        # Check: Omit terms that have zero matching in chunks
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

            # Add the current token’s contribution
            # to that chunk’s BM25 scores total
            if chunk_id not in scores:
                scores[chunk_id] = 0.0
                matched_terms[chunk_id] = set()
            scores[chunk_id] += term_score
            matched_terms[chunk_id].add(token)

    # Query coverage, filename, and test boosting

    # Creates a set of unique terms and counts terms
    query_token_set = set(query_tokens)
    num_unique_q = max(len(query_token_set), 1)

    # Detects whether the user explicitly searched for test(s).
    wants_tests = "test" in query_token_set or "tests" in query_token_set

    # Finds highest IDF among query terms filename-stem weighting.
    # 1e-6 prevents division by zero.
    max_q_idf = max(
        (index.idf.get(t, 0.0) for t in query_token_set), default=1.0
    )
    # 0.000001 prevents idf becoming negative or zero; used later in division
    safe_max_idf = max(max_q_idf, 1e-6)

    # Processes every chunk that matched at least one query term.

    for chunk_id in list(scores.keys()):
        # checks matching number of query terms and
        # chunk matching all query terms receives a 30% boost
        # chunk matching half receives a 15% boost.
        coverage = len(matched_terms.get(chunk_id, ())) / num_unique_q
        scores[chunk_id] *= 1.0 + 0.30 * coverage

        # Loads the chunk's file path. If none is available,
        # the chunk receives no filename-based adjustments.
        meta = index.chunk_metadata.get(chunk_id, {})
        file_path = str(meta.get("file_path", ""))
        if not file_path:
            continue

        # Penalizes test files by 35% unless query explicitly requests tests
        if not wants_tests and (
            "/tests/" in file_path or file_path.startswith("tests/")
        ):
            scores[chunk_id] *= 0.65

        # Extracts filename-stem tokens and finds
        # which query terms appear in the filename.
        # .stem removes ext, but keeps the path + file_name
        stem_tokens = set(tokenize(Path(file_path).stem))

        # & - intersection operator returns match in both sets
        matched_stem = query_token_set & stem_tokens

        # Only applies the boost when query terms match filename tokens.
        if matched_stem and stem_tokens:
            # Measures how many stem tokens are useful matches.
            stem_precision = len(matched_stem) / len(stem_tokens)

            # Weights matched filename terms by their corpus idf.
            idf_weight = sum(
                index.idf.get(t, 0.0) / safe_max_idf
                for t in matched_stem
            )

            # Multiplies 20% * capped idf_weight * ^2 precesion
            # adds it to scores[chunk_id]
            boost = (
                0.20
                * min(idf_weight, 2.5)
                * (stem_precision ** 2)
            )
            scores[chunk_id] *= 1.0 + boost

    # Sort descending by score
    ranked_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    return ranked_results[:top_k]


def main() -> None:
    """Test retrieval engine against a mocked index."""

    # Perform indexing of the test corpus
    test_repo = Path("data/raw/test_repo")
    test_repo.mkdir(parents=True, exist_ok=True)

    output_dir = Path("data/processed")

    print("---Run 1: Initial Indexing ---")
    build_index(test_repo, output_dir)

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
            f"Critical Error: The file at '{index_path}' is not valid JSON.\n"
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
        "tisk",
        "печать",
        "pony",
        "cycling",
        "like",
        "test"
    ]

    for query in queries:
        print(f"\n--- Searching for: '{query} ---")
        results = search_bm25(query, index)

        if not results:
            print("No results found.")
            continue

        for rank, (chunk_id, score) in enumerate(results, 1):
            metadata = index.chunk_metadata.get(chunk_id, {})
            char_start = int(metadata.get("first_character_index", 0))
            char_end = int(metadata.get("last_character_index", 0))

            file_path = str(metadata.get("file_path", "Unknown"))

            file_relative_path = Path(file_path)
            if file_relative_path.exists():
                source_file = file_relative_path
            else:
                source_file = test_repo / file_relative_path

            if not source_file.exists():
                print(f"Missing source file: {source_file}", file=sys.stderr)

            # test_path = Path("data/raw/test_repo")
            # source_file = test_path / file_path
            source_text = source_file.read_text(errors='ignore')
            raw_chunk = source_text[char_start:char_end + 1]

            print(
                f"Rank: {rank} \n"
                f"Score: {score:.4f} \n"
                f"File: {file_path} \n"
                f"Source file: {source_file} \n"
                f"Chars: {char_start}-{char_end} \n"
                f"Chunk: {repr(raw_chunk)}\n\n"
            )


if __name__ == "__main__":
    main()
