"""
Orchestrates corpus traversal, syntax-aware chunking, tokenization,
and incremental BM25/IDF indexing with separate progress bars.
    Determines if the state of the corpuse has changed.
    Reads changed files, chunks them, adds them to idf
    Builds IDF scores.
    Exports IDF scores and current state into state file.
"""

import json
from pathlib import Path
from typing import Callable, Any

from tqdm import tqdm

from src.config import ConfigManager
from src.indexing.traversal import (
    load_index_state,
    save_index_state,
    scan_corpus,
)
from src.indexing.chunking import chunk_text
from src.indexing.idf import BM25Index, IndexCorruptionError
# FIX: Lazy-import vector_index inside _update_vector_index to avoid
# importing torch/transformers during mandatory BM25-only indexing.


def check_writable(output_dir: Path, err_cls: type[Exception]) -> None:
    """Fail-fast check ensuring output_dir is writable."""

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        test_file = output_dir / ".write_test"
        test_file.touch()
        test_file.unlink()

    except OSError as err:
        raise err_cls(
            f"Cannot write to '{output_dir}': {err}."
        ) from None


def _extract_md_breadcrumbs(prefix_lines: list[str]) -> str:
    """Build active Markdown heading hierarchy, ignoring code fences."""

    # Extracts current heading structure for chunk
    # Heading hierarchy normalization

    stack: list[tuple[int, str]] = []
    in_fence = False

    for line in prefix_lines:
        # Skipping fence ``` and content not #
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence or not stripped.startswith("#"):
            continue

        # Counts heading level and non-heading lines
        # hashes is int = all ch - lstrip("#") = 24 - 20 = 4#
        hashes = len(stripped) - len(stripped.lstrip("#"))
        title = stripped[hashes:].strip()

        # Accepts only valid md headings with levels #1-#6 and non-empty
        if 1 <= hashes <= 6 and title:
            while stack and stack[-1][0] >= hashes:
                stack.pop()
            stack.append((hashes, title))

    return " > ".join(title for _, title in stack)


def _extract_context_header(
    text: str,
    start: int,
    suffix: str,
    stored_path: str,
) -> str:
    """Build a metadata header with file path and heading/symbol context."""

    # Heading hierarchy + Field boosting
    header_parts = [f"File: {stored_path}"]
    prefix_lines = text[:start].splitlines()

    if suffix in {".md", ".rst"}:
        # Finds the active heading hierarchy before the chunk.
        breadcrumbs = _extract_md_breadcrumbs(prefix_lines)
        if breadcrumbs:
            header_parts.append(f"Section: {breadcrumbs}")

        # Boost doc path and heading hierarchy (BM25F-style)
        # header contains File \n Section data
        # returns double header to increase stronger BM25 weighting.
        header = "\n".join(header_parts)
        return f"{header}\n{header}"

    if suffix == ".py":
        # Receive symbol context indstead, class and def preceeding chunk
        # or just File name if no class or def in file
        for line in reversed(prefix_lines):
            stripped = line.strip()
            if stripped.startswith(("class ", "def ", "async def ")):
                header_parts.append(f"Symbol: {stripped}")
                break

    # All other file ext get just File name as context
    return "\n".join(header_parts)


def _chunk_files(
    files: list[tuple[Path, str]],
    max_chunk_size: int,
    overlap: int,
    config: dict[str, Any] | None = None,
) -> tuple[list[tuple[str, str, int, int, str]], int]:
    """Read and chunk files with a dedicated file/s progress bar."""

    # [chunk_id, enriched+chunked text, start, end, chunk path]
    pending_chunks: list[tuple[str, str, int, int, str]] = []
    skipped = 0

    for file_path, stored_path in tqdm(
        files, desc="Chunking", unit="file"
    ):
        try:
            text = file_path.read_text(encoding="utf-8")
            suffix = file_path.suffix.lower()
            chunks = chunk_text(
                text, suffix, max_chunk_size, overlap, config=config
            )
            for start, end, chunk_str in chunks:
                chunk_id = f"{stored_path}_{start}_{end}"
                header = _extract_context_header(
                    text, start, suffix, stored_path
                )
                enriched = f"{header}\n{chunk_str}"
                pending_chunks.append(
                    (chunk_id, enriched, start, end, stored_path)
                )
        except (OSError, UnicodeDecodeError):
            skipped += 1

    return pending_chunks, skipped


def _update_vector_index(
    output_dir: Path,
    pending_chunks: list[tuple[str, str, int, int, str]],
    deleted_paths: list[str],
    changed_files: list[tuple[Path, str]],
    incremental: bool,
    embed_model_name: str,
) -> None:
    """Bonus1: Build or incrementally update the semantic vector index."""

    # FIX: Deferred import of torch/transformers-backed vector_index.
    from src.indexing.vector_index import (
        SemanticEmbedder,
        VectorIndex,
        VectorIndexError,
    )

    embedder = SemanticEmbedder(model_name=embed_model_name)
    v_index: VectorIndex

    if incremental:
        try:
            v_index = VectorIndex.load(output_dir)
            for del_path in deleted_paths:
                v_index.remove_file(del_path)
            for _, stored_path in changed_files:
                v_index.remove_file(stored_path)

        except VectorIndexError:
            v_index = VectorIndex(model_name=embed_model_name)
    else:
        v_index = VectorIndex(model_name=embed_model_name)

    chunk_ids = [c[0] for c in pending_chunks]
    texts = [c[1] for c in pending_chunks]
    v_index.add_chunks(chunk_ids, texts, embedder, show_progress=True)
    v_index.save(output_dir)


def build_index(
    repo_path: Path,
    output_dir: Path,
    max_chunk_size: int = 2000,
    overlap: int = 200,
    allowed_exts: set[str] | None = None,
    warn_fn: Callable[[str], None] | None = None,
    err_cls: type[Exception] = RuntimeError,
    build_semantic: bool = False,
    embed_model_name: str = "",
    config: dict[str, Any] | None = None,
) -> None:
    """
    Build or incrementally update the BM25 index for repo_path.
    Displays separate tqdm bars for Chunking and Tokenizing.
    """

    # Validates output_dir
    check_writable(output_dir, err_cls)

    # Checks extensions using ConfigManager as single source of truth
    if allowed_exts is not None:
        exts = {ext.lower() for ext in allowed_exts}
    elif config and "allowed_extensions" in config:
        exts = {
            str(ext).lower() for ext in config["allowed_extensions"]
        }
    else:
        default_cfg = ConfigManager()
        default_cfg.load("config.json")
        exts = {
            str(ext).lower()
            for ext in default_cfg.get("allowed_extensions")
        }

    # Sets default file names and signature
    state_file = output_dir / "index_state.json"
    index_file = output_dir / "bm25_index.json"
    config_sig = f"{max_chunk_size}:{overlap}"

    # Tries to load previous corpus index state
    previous_state = load_index_state(state_file)

    # Traverses corpus
    try:
        all_files, changed_files, deleted_paths, current_state = scan_corpus(
            repo_path, exts, previous_state
        )
    except (FileNotFoundError, NotADirectoryError) as err:
        raise err_cls(str(err)) from None

    if not all_files:
        raise err_cls("No valid files found to index.")

    # Checks v_index state
    vec_file = output_dir / "vector_embeddings.npy"

    try:
        has_index = index_file.exists()
        has_vec = vec_file.exists()

    except OSError as err:
        raise err_cls(
            f"Cannot inspect index files in '{output_dir}': {err}."
        ) from None

    # Check incrementation.
    # Previous index_state holds stamp "__chunk_config__": "2000:200"
    # Stamps must match, otherwise rebuild
    can_increment = (
        has_index
        and previous_state.get("__chunk_config__") == config_sig
        and (not build_semantic or has_vec)
    )

    # Instantiate empty index object
    index: BM25Index | None = None

    # Check incremintation and try to load index
    if can_increment:
        if not changed_files and not deleted_paths:
            print("No files modified. Index is up to date.")
            return

        try:
            index = BM25Index.load(index_file)
        except (
            OSError,
            json.JSONDecodeError,
            UnicodeDecodeError,
            TypeError,
            IndexCorruptionError,
        ):
            index = None

    # Update present index or rebuild anew
    if index is not None:
        for del_path in deleted_paths:
            index.remove_file(del_path)
        for _, stored_path in changed_files:
            index.remove_file(stored_path)
        files_to_chunk = changed_files
    else:
        index = BM25Index()
        files_to_chunk = all_files

    # Chunk files
    pending_chunks, skipped = _chunk_files(
        files_to_chunk, max_chunk_size, overlap, config=config
    )
    if skipped and warn_fn is not None:
        warn_fn(f"Skipped {skipped} unreadable or non-UTF-8 file(s).")

    for chunk_id, chunk_str, start, end, stored_path in tqdm(
        pending_chunks, desc="Tokenizing", unit="chunk"
    ):
        index.add_chunk(chunk_id, chunk_str, start, end, stored_path)

    if not index.doc_lengths:
        raise err_cls("Indexing produced zero chunks. Nothing saved.")

    # IDF BM25Index and save current signature
    index.build()
    current_state["__chunk_config__"] = config_sig

    # Save BM25Index and current index_state traversal index
    try:
        index.save(index_file)
        save_index_state(state_file, current_state)
        # FIX: Pre-warm signature-validated pickle cache during index so
        # subsequent cold-start searches skip JSON parsing & validation.
        from src.retrieval.cache import IndexCache

        sig = IndexCache.file_signature(index_file)
        IndexCache._save_disk_cache(
            output_dir / "bm25_index.pkl",
            output_dir / "bm25_index.sig",
            index,
            sig,
        )
    except OSError as err:
        raise err_cls(f"Failed to save index to '{index_file}': "
                      f"{err}.") from None

    # Bonus 1: Semantic Search
    if build_semantic:
        if not embed_model_name:
            raise err_cls("embed_model_name is required for semantic index.")
        _update_vector_index(
            output_dir=output_dir,
            pending_chunks=pending_chunks,
            deleted_paths=deleted_paths,
            changed_files=changed_files,
            incremental=(files_to_chunk is changed_files),
            embed_model_name=embed_model_name,
        )

    print(
        f"Ingestion complete! Indexed {len(index.doc_lengths)} "
        f"chunks under {output_dir}"
    )


def main() -> None:
    """Test incremental indexing on data/raw/test_repo."""

    test_repo = Path("data/raw/test_repo")
    output_dir = Path("data/processed")
    if not test_repo.exists():
        print(f"Directory '{test_repo}' not found.")
        return
    build_index(test_repo, output_dir, max_chunk_size=500, overlap=50)


if __name__ == "__main__":
    main()
