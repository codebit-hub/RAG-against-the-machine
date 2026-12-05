"""
Batch dataset execution for BM25 retrieval and LLM answer generation.
Reads and writes JSON payloads validated against src/models.py.
"""

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from pydantic import ValidationError
from tqdm import tqdm

from src.models import (
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from src.config import ConfigManager
from src.indexing.tokenizer import tokenize
from src.indexing.idf import BM25Index
from src.retrieval.search import search_bm25
from src.generation.prompts import build_context_string

# Defer torch/transformers-backed imports to TYPE_CHECKING so
# search_dataset in mandatory BM25-only mode avoids ML cold-start overhead.
if TYPE_CHECKING:
    from src.indexing.vector_index import SemanticEmbedder, VectorIndex


def _read_json(path: Path, label: str, err_cls: type[Exception]) -> Any:
    """Load JSON from disk and wrap parse/I/O failures in err_cls."""

    # Validate input path
    try:
        if "\x00" in str(path):
            raise err_cls(f"Invalid {label} path: contains null byte.")

        if not path.exists() or not path.is_file():
            raise err_cls(f"{label} '{path}' not found.")

        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    except err_cls:
        # Raises custom passed exception
        raise

    except json.JSONDecodeError as err:
        raise err_cls(
            f"Malformed JSON in {label} '{path}' "
            f"(line {err.lineno}, col {err.colno})."
        ) from None

    except (OSError, UnicodeDecodeError) as err:
        raise err_cls(f"Cannot read {label} '{path}': {err}.") from None


def _write_json(path: Path, content: str, err_cls: type[Exception]) -> None:
    """Write serialized JSON atomically via a temporary file."""

    try:
        # Validates output path
        if "\x00" in str(path):
            raise err_cls("Invalid output path: contains null byte.")

        if path.exists() and path.is_dir():
            raise err_cls(f"Output path '{path}' is a directory.")

        path.parent.mkdir(parents=True, exist_ok=True)

        # Automical save writing to json
        tmp_path = path.with_suffix(".tmp")
        tmp_path.write_text(content, encoding="utf-8")
        tmp_path.replace(path)

    except OSError as err:
        raise err_cls(f"Cannot write output '{path}': {err}.") from None


def _to_sources(
    results: list[tuple[str, float]], index: BM25Index
) -> list[MinimalSource]:
    """Map BM25 (chunk_id, score) hits to MinimalSource models."""

    sources: list[MinimalSource] = []

    for chunk_id, _ in results:
        meta = index.chunk_metadata.get(chunk_id)

        if not meta:
            continue

        sources.append(
            MinimalSource(
                file_path=str(meta.get("file_path", "")),
                first_character_index=int(
                    meta.get("first_character_index", 0)
                ),
                last_character_index=int(
                    meta.get("last_character_index", 0)
                ),
            )
        )
    return sources


def run_search_dataset(
    cfg: ConfigManager,
    index: BM25Index,
    dataset_path: Path,
    save_directory: Path,
    top_k: int,
    err_cls: type[Exception],
    vector_index: "VectorIndex | None" = None,
    embedder: "SemanticEmbedder | None" = None,
    expand_query: bool = False,
    rerank: bool = False,
) -> Path:
    """Run search over a dataset and save StudentSearchResults JSON."""

    # Validates inputs
    if top_k <= 0:
        raise err_cls(
            f"'k' must be > 0 (got {top_k}). Operation is not possible."
        )
    if save_directory.exists() and not save_directory.is_dir():
        raise err_cls(
            f"Output path '{save_directory}' is a file, not a directory."
        )

    # Reads input json
    raw = _read_json(dataset_path, "Dataset", err_cls)

    try:
        # Pydantic constraint validation parses raw into RagDataset
        dataset = RagDataset.model_validate(raw)

    except ValidationError as err:
        raise err_cls(f"Invalid dataset format: {err}") from None

    # Collects input data
    k1 = float(cfg.get("bm25_k1"))
    b = float(cfg.get("bm25_b"))
    lexical_weight = float(cfg.get("lexical_weight"))
    semantic_weight = round(1.0 - lexical_weight, 4)
    hybrid_method = str(cfg.get("hybrid_method"))
    # FIX: Lazy-import optional query expansion, reranker, and hybrid search.
    expander: Any = None
    if expand_query:
        from src.retrieval.query_expansion import QueryExpander

        expander = QueryExpander()
    reranker: Any = None
    if rerank:
        from src.retrieval.reranker import CrossEncoderReranker

        reranker = CrossEncoderReranker()
    hybrid_fn: Any = None
    if vector_index is not None and embedder is not None:
        from src.retrieval.hybrid import search_hybrid

        hybrid_fn = search_hybrid
    fetch_k = max(top_k, 25) if reranker is not None else top_k

    # Performs search
    items: list[MinimalSearchResults] = []

    for entry in tqdm(dataset.rag_questions, desc="Searching Dataset"):
        query_text = entry.question.strip()
        if top_k == 0 or not query_text or not tokenize(query_text):
            sources: list[MinimalSource] = []
        else:
            search_query = (
                expander.expand(query_text)
                if expander is not None
                else query_text
            )
            if hybrid_fn is not None:
                hits = hybrid_fn(
                    search_query,
                    index,
                    vector_index,
                    embedder,
                    k=fetch_k,
                    lexical_weight=lexical_weight,
                    semantic_weight=semantic_weight,
                    k1=k1,
                    b=b,
                    method=hybrid_method,
                )
            else:
                hits = search_bm25(
                    search_query, index, top_k=fetch_k, k1=k1, b=b
                )
            if reranker is not None:
                hits = reranker.rerank(
                    query_text, hits, index, top_k=top_k
                )
            sources = _to_sources(hits, index)

        items.append(
            MinimalSearchResults(
                question_id=entry.question_id,
                question=entry.question,
                retrieved_sources=sources,
            )
        )

    # Saves search results to json file

    # Builds and validates output Pydantic model from search results, top_k.
    payload = StudentSearchResults(search_results=items, k=top_k)

    # sets output path to save directory using input dataset’s filename.
    out_file = save_directory / dataset_path.name

    # serializes payload to indented JSON and writes it atomically to out_file
    _write_json(out_file, payload.model_dump_json(indent=2), err_cls)

    return out_file


def run_answer_dataset(
    cfg: ConfigManager,
    index: BM25Index,
    corpus_path: Path,
    results_path: Path,
    save_directory: Path,
    warn_fn: Callable[[str], None],
    err_cls: type[Exception],
    model: str = "local",
) -> Path:
    """Answers a dataset and save StudentSearchResultsAndAnswer."""

    # Validates inputs
    if save_directory.exists() and not save_directory.is_dir():
        raise err_cls(
            f"Output path '{save_directory}' is a file, not a directory."
        )

    raw = _read_json(results_path, "Search results", err_cls)

    try:
        search_res = StudentSearchResults.model_validate(raw)
    except ValidationError as err:
        raise err_cls(
            f"Invalid StudentSearchResults format: {err}"
        ) from None

    # Loads model and default params
    from src.generation.registry import LLMRegistry

    registry = LLMRegistry(str(cfg.get("model_id")), cfg=cfg)
    max_chars = int(cfg.get("max_context_chars"))
    answered: list[MinimalAnswer] = []

    # Performs batch answering
    for item in tqdm(search_res.search_results, desc="Answering Dataset"):
        if not item.retrieved_sources:
            answer_text = "I cannot answer this based on the provided context."
        else:
            # Build (chunk_id, rank_score) pairs from stored source spans
            pairs = [
                (
                    f"{src.file_path}_{src.first_character_index}_"
                    f"{src.last_character_index}",
                    1.0,
                )
                for src in item.retrieved_sources
            ]

            # Validates corpus path
            if not corpus_path.exists() or not corpus_path.is_dir():
                raise err_cls(
                    f"Corpus directory '{corpus_path}' not found."
                )

            # Builds context
            context = build_context_string(
                pairs, index, corpus_path, max_chars
            )

            # Answers query
            try:
                answer_text, _ = registry.generate_with_fallback(
                    model, item.question, context, verbose=False
                )

            except Exception as err:
                warn_fn(
                    f"Generation failed for '{item.question_id}': {err}"
                )
                answer_text = (
                    "I cannot answer this based on the provided context."
                )

        answered.append(
            MinimalAnswer(
                question_id=item.question_id,
                question=item.question,
                retrieved_sources=item.retrieved_sources,
                answer=answer_text,
            )
        )

    # Pydantic validation of received payload answers
    payload = StudentSearchResultsAndAnswer(
        search_results=answered, k=search_res.k
    )
    # Saving answers into output file
    out_file = save_directory / results_path.name
    _write_json(out_file, payload.model_dump_json(indent=2), err_cls)

    return out_file
