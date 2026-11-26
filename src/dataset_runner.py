"""
Batch dataset execution for BM25 retrieval and LLM answer generation.
Reads and writes JSON payloads validated against src/models.py.
"""

import json
from pathlib import Path
from typing import Any, Callable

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
from src.indexing.vector_index import SemanticEmbedder, VectorIndex
from src.retrieval.hybrid import search_hybrid
from src.retrieval.search import search_bm25
from src.generation.prompts import build_context_string
from src.retrieval.query_expansion import QueryExpander
from src.retrieval.reranker import CrossEncoderReranker


def _read_json(path: Path, label: str, err_cls: type[Exception]) -> Any:
    """Load JSON from disk and wrap parse/I/O failures in err_cls."""
    try:
        if "\x00" in str(path):
            raise err_cls(f"Invalid {label} path: contains null byte.")
        if not path.exists() or not path.is_file():
            raise err_cls(f"{label} '{path}' not found.")
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except err_cls:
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
        if "\x00" in str(path):
            raise err_cls("Invalid output path: contains null byte.")
        if path.exists() and path.is_dir():
            raise err_cls(f"Output path '{path}' is a directory.")
        path.parent.mkdir(parents=True, exist_ok=True)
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
    vector_index: VectorIndex | None = None,
    embedder: SemanticEmbedder | None = None,
    expand_query: bool = False,
    rerank: bool = False,
) -> Path:
    """Run search over a dataset and save StudentSearchResults JSON."""
    if save_directory.exists() and not save_directory.is_dir():
        raise err_cls(
            f"Output path '{save_directory}' is a file, not a directory."
        )
    raw = _read_json(dataset_path, "Dataset", err_cls)
    try:
        dataset = RagDataset.model_validate(raw)
    except ValidationError as err:
        raise err_cls(f"Invalid dataset format: {err}") from None

    k1 = float(cfg.get("bm25_k1"))
    b = float(cfg.get("bm25_b"))
    expander = QueryExpander() if expand_query else None
    reranker = CrossEncoderReranker() if rerank else None
    fetch_k = max(top_k, 25) if reranker is not None else top_k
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
            if vector_index is not None and embedder is not None:
                hits = search_hybrid(
                    search_query,
                    index,
                    vector_index,
                    embedder,
                    k=fetch_k,
                    k1=k1,
                    b=b,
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

    payload = StudentSearchResults(search_results=items, k=top_k)
    out_file = save_directory / dataset_path.name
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

    from src.generation.registry import LLMRegistry

    registry = LLMRegistry(str(cfg.get("model_id")))

    # try:
    #     generator = LocalGenerator(model_id=str(cfg.get("model_id")))
    # except Exception as err:
    #     raise err_cls(f"Failed to initialize LLM: {err}") from None

    max_chars = int(cfg.get("max_context_chars"))
    answered: list[MinimalAnswer] = []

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
            if not corpus_path.exists() or not corpus_path.is_dir():
                raise err_cls(
                    f"Corpus directory '{corpus_path}' not found."
                )
            context = build_context_string(
                pairs, index, corpus_path, max_chars
            )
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

    payload = StudentSearchResultsAndAnswer(
        search_results=answered, k=search_res.k
    )
    out_file = save_directory / results_path.name
    _write_json(out_file, payload.model_dump_json(indent=2), err_cls)
    return out_file
