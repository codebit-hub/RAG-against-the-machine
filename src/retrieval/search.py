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

# FIX: Cache tokenized filename stem and directory tokens per file_path
# to avoid re-running regex/unicode tokenization inside the per-hit loop.
_PATH_TOKEN_CACHE: dict[str, tuple[frozenset[str], frozenset[str]]] = {}


def _get_path_tokens(
    file_path: str,
) -> tuple[frozenset[str], frozenset[str]]:
    """Return cached (stem_tokens, dir_tokens) for a corpus file_path."""

    cached = _PATH_TOKEN_CACHE.get(file_path)
    if cached is not None:
        return cached

    p = Path(file_path)
    stem_tokens = frozenset(tokenize(p.stem))
    dir_parts = [
        part
        for part in p.parent.parts
        if part not in {".", "data", "raw"} and not part.startswith("vllm-")
    ]
    dir_tokens = frozenset(tokenize(" ".join(dir_parts)))
    result = (stem_tokens, dir_tokens)
    _PATH_TOKEN_CACHE[file_path] = result
    return result


# FIX2: Brand/model proper nouns that should not trigger code-query mode.
_NON_CODE_PROPER_NOUNS: frozenset[str] = frozenset(
    {
        "vllm", "huggingface", "openai", "pytorch", "tensorflow",
        "fastapi", "pydantic", "github", "buildkite", "cmake",
        "cmakelists", "rocm", "cuda", "triton", "flashinfer",
        "deepspeed", "megatron", "qwen", "llama", "mistral",
        "gemma", "deepseek", "bitblas", "marlin",
    }
)


def _has_code_identifier(query: str) -> bool:
    """Return True if query contains genuine code-style identifiers."""

    # FIX2: Ignore brand/model names like 'vLLM', 'HuggingFace', and
    # hyphenated model names like 'Qwen2.5-Omni' so NL docs queries
    # still receive natural-language docs boosting.
    for word in query.split():
        cleaned = word.strip(".,?!:;()[]{}\"'`").removesuffix("'s")
        if not cleaned:
            continue
        if "_" in cleaned or "::" in cleaned or cleaned.endswith(".py"):
            return True
        if (
            "-" not in cleaned
            and cleaned.lower() not in _NON_CODE_PROPER_NOUNS
            and any(c.isupper() for c in cleaned[1:])
            and any(c.islower() for c in cleaned)
        ):
            return True
    return False


def _is_doc_path(file_path: str) -> bool:
    """Return True if file_path points to documentation or Markdown/RST."""

    return (
        "/docs/" in file_path
        or file_path.startswith("docs/")
        or file_path.endswith((".md", ".rst"))
    )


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

    # Detects whether the user explicitly searched for test(s) or examples.
    wants_tests = "test" in query_token_set or "tests" in query_token_set
    wants_examples = (
        "example" in query_token_set or "examples" in query_token_set
    )
    is_nl_query = not _has_code_identifier(query)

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

        # FIX2: Stronger NL-query docs/code weighting so docs are not
        # drowned out by high-TF Python implementation files.
        if is_nl_query:
            if "/.buildkite/" in file_path or file_path.startswith(
                ".buildkite/"
            ):
                scores[chunk_id] *= 0.65
            elif not wants_examples and (
                "/examples/" in file_path or file_path.startswith("examples/")
            ):
                scores[chunk_id] *= 0.75
            elif _is_doc_path(file_path):
                scores[chunk_id] *= 1.40
            elif file_path.endswith(".py") and (
                "/vllm/" in file_path or file_path.startswith("vllm/")
            ):
                scores[chunk_id] *= 0.85

        # FIX: Use cached stem and directory-path tokens per file_path.
        stem_tokens, dir_tokens = _get_path_tokens(file_path)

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

        # FIX: Boost directory-path matches (e.g. docs/cli/bench, tpu).
        matched_dir = query_token_set & dir_tokens
        if matched_dir and dir_tokens:
            dir_precision = len(matched_dir) / len(dir_tokens)
            dir_idf = sum(
                index.idf.get(t, 0.0) / safe_max_idf
                for t in matched_dir
            )
            dir_boost = 0.12 * min(dir_idf, 2.0) * dir_precision
            scores[chunk_id] *= 1.0 + dir_boost

    # Sort descending by score
    ranked_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    # FIX: Apply gentle per-file diversity decay in top candidate pool
    # so one file does not occupy 4+ of the top-k slots.
    pool_size = max(top_k * 4, 30)
    pool = ranked_results[:pool_size]
    file_counts: dict[str, int] = {}
    diversified: list[tuple[str, float]] = []
    for chunk_id, sc in pool:
        meta = index.chunk_metadata.get(chunk_id, {})
        fpath = str(meta.get("file_path", ""))
        cnt = file_counts.get(fpath, 0)
        file_counts[fpath] = cnt + 1
        if cnt == 0:
            adj = sc
        elif cnt == 1:
            adj = sc * 0.90
        else:
            adj = sc * 0.78
        diversified.append((chunk_id, adj))

    diversified.sort(key=lambda x: x[1], reverse=True)
    top_hits = diversified[:top_k]

    # FIX2: For NL queries, guarantee up to 2 doc slots in top_k when doc
    # candidates exist in the top pool so code doesn't fill all top_k spots.
    if is_nl_query and top_k >= 3:
        in_top = {cid for cid, _ in top_hits}
        doc_count = sum(
            1
            for cid, _ in top_hits
            if _is_doc_path(
                str(index.chunk_metadata.get(cid, {}).get("file_path", ""))
            )
        )
        if doc_count < 2:
            extra_docs = [
                (cid, sc)
                for cid, sc in diversified[top_k:]
                if cid not in in_top
                and _is_doc_path(
                    str(
                        index.chunk_metadata.get(cid, {}).get(
                            "file_path", ""
                        )
                    )
                )
            ]
            needed = min(2 - doc_count, len(extra_docs))
            if needed > 0:
                non_doc_indices = [
                    idx
                    for idx, (cid, _) in enumerate(top_hits)
                    if not _is_doc_path(
                        str(
                            index.chunk_metadata.get(cid, {}).get(
                                "file_path", ""
                            )
                        )
                    )
                ]
                for idx, doc_hit in zip(
                    reversed(non_doc_indices), extra_docs[:needed]
                ):
                    top_hits[idx] = doc_hit
                top_hits.sort(key=lambda x: x[1], reverse=True)

    return top_hits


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
