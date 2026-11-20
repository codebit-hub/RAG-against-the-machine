"""
Master CLI Orchestrator for the RAG Pipeline.
Enhanced by externalized config.json default parameterization.
Exposes index, search, search_dataset, answer, and answer_dataset.
Handles edge cases gracefully without exposing Python tracebacks.
Handles degenerate inputs and I/O errors gracefully without tracebacks.
    Python Fire CLI
        Main initiates Fire_CLI class via Python Fire CLI.
            Fire_CLI launches ConfigManager() and processes config.json,
            providing sanitized default input and output paths.
        _warn() is used for outputing errors and warnings via sys.stderr.
        _resolve_path() sanitize CLI path args and expands user home dir.
        _validate_query() rejects None or blank queries before searching.
        _validate_positive_int() ensures CLI integer args are valid.
        _load_index_safely() loads BM25 index and catches all bugs.
        _validate_dir() verifies directory exists without OS path error."
        index() ingests data/raw/ and builds BM25 index.
            Validates paths, chunk_size and overlap.
            Instantiates BM25Index()
            Loads each corpus file into memory.
            Uses tqdm for in-progress status display.
            For each file:
                It reads its content as text.
                Chunks that text with syntax-aware chunker.
                Creates chunk_ids.
                Adds each chunk to index for generating IDF.
                Builds IDF index.
                Saves IDF index as .json to designated processed directory.
        search() performs retrieval and returns top-k sources
            for a single query.
            Validates whether the query is empty.
            Loads IDF index from saved persistent .json file.
            Validates the contents of the query for tokanizing.
            Tokanizes the query and uses it to perform a search.
            Prints out search results.
        answer() - answers a single query based on retrieved search results.
            Validates query.
            Generates index from saved, persistent IDF index .json.
            Tokanizes query.
            Performs search in corpus for context.
            Builds context strings.
            Instantiates LocalGenerator() to communicate with LLM.
            Sends the prompt and context to LLM for asnswering.
            Outputs the final, concise answer.
"""

import json
import sys
from pathlib import Path
from typing import Any

import fire  # type: ignore
from tqdm import tqdm  # type: ignore

from src.config import ConfigManager
from src.dataset_runner import run_answer_dataset, run_search_dataset
from src.generation.prompts import build_context_string, ContextBuildError
from src.indexing.chunking import chunk_text
from src.indexing.idf import BM25Index, IndexCorruptionError
from src.indexing.tokenizer import tokenize
from src.retrieval.search import search_bm25


class CLIError(Exception):
    """Raised on recoverable CLI errors so methods remain unit-testable."""


class Fire_CLI:
    """CLI for RAG pipeline."""

    def __init__(self, config_path: str | None = None) -> None:
        """Initialize configuration and load safe defaults."""
        self.cfg = ConfigManager()

        if config_path is not None:
            resolved = self._resolve_path(
                config_path, Path("config.json"), "config_path"
            )
            try:
                is_file = resolved.exists() and resolved.is_file()
            except OSError as err:
                raise CLIError(
                    f"Invalid config_path '{resolved}': {err}."
                ) from None
            if not is_file:
                raise CLIError(f"Config file '{resolved}' not found.")
            self.cfg.load(str(resolved))
        else:
            self.cfg.load("config.json")

        self.corpus_path = Path(
            str(self.cfg.get("default_corpus_path"))
        ).expanduser()
        self.index_dir = Path(
            str(self.cfg.get("default_index_dir"))
        ).expanduser()
        self.allowed_exts: set[str] = {
            ext.lower() for ext in self.cfg.get("allowed_extensions")
        }

    def _warn(self, msg: str) -> None:
        """Print warnings safely to stderr."""
        print(f"Warning: {msg}", file=sys.stderr)

    def _resolve_path(
        self,
        path_arg: Any,
        default: Path,
        name: str = "path",
    ) -> Path:
        """Sanitize CLI path arguments and expand user home directory."""
        if path_arg is None:
            return default

        cleaned = str(path_arg).strip()
        if not cleaned:
            raise CLIError(f"'{name}' cannot be empty.")

        if "\x00" in cleaned:
            raise CLIError(f"Invalid '{name}': contains null byte.")

        if len(cleaned) > 4096:
            raise CLIError(
                f"Invalid '{name}': path exceeds 4096 characters."
            )

        return Path(cleaned).expanduser()

    def _validate_dir(self, path: Path, label: str) -> None:
        """Verify directory exists without leaking OS path error."""
        try:
            exists = path.exists() and path.is_dir()
        except OSError as err:
            raise CLIError(f"Invalid {label} '{path}': {err}.") from None

        if not exists:
            raise CLIError(f"{label} '{path}' not found.")

    def _validate_query(self, query: Any) -> str:
        """Reject None or blank queries before searching."""
        if query is None:
            raise CLIError("Query cannot be None or empty.")

        query_str = str(query).strip()
        if not query_str:
            raise CLIError("Query cannot be empty.")

        return query_str

    def _validate_positive_int(
        self, value: Any, default: int, name: str
    ) -> int:
        """Ensure CLI integer args are valid and positive."""
        if value is None:
            return default

        if isinstance(value, bool) or not isinstance(value, int):
            self._warn(
                f"'{name}' must be an integer. Using default ({default})."
            )
            return default

        if value <= 0:
            self._warn(f"'{name}' must be > 0. Using default ({default}).")
            return default

        return value

    def _load_index_safely(self, index_dir: Path) -> BM25Index:
        """Load index and catch corruption or I/O errors."""
        index_path = index_dir / "bm25_index.json"

        try:
            return BM25Index.load(index_path)

        except FileNotFoundError:
            raise CLIError(
                f"Index not found at '{index_path}'. Run 'index' first."
            ) from None

        except json.JSONDecodeError as err:
            raise CLIError(
                f"Invalid JSON at '{index_path}' "
                f"(Line {err.lineno}, Col {err.colno})."
            ) from None

        except (UnicodeDecodeError, TypeError) as err:
            raise CLIError(
                f"Corrupted index file at '{index_path}': {err}."
            ) from None

        except OSError as err:
            raise CLIError(
                f"I/O failure reading '{index_path}': {err.strerror}."
            ) from None

        except IndexCorruptionError as err:
            raise CLIError(str(err)) from None

    def index(
        self,
        max_chunk_size: int | None = None,
        corpus_path: str | None = None,
        index_dir: str | None = None,
    ) -> None:
        """Ingest corpus files and build the BM25 index."""
        chunk_size = self._validate_positive_int(
            max_chunk_size,
            int(self.cfg.get("default_max_chunk_size")),
            "max_chunk_size",
        )
        overlap = int(self.cfg.get("chunk_overlap"))
        if overlap >= chunk_size:
            overlap = max(chunk_size - 1, 0)

        target_corpus = self._resolve_path(
            corpus_path, self.corpus_path, "corpus_path"
        )
        self._validate_dir(target_corpus, "Corpus directory")

        target_index_dir = self._resolve_path(
            index_dir, self.index_dir, "index_dir"
        )
        try:
            if target_index_dir.exists() and not target_index_dir.is_dir():
                raise CLIError(
                    f"Index path '{target_index_dir}' is a file, "
                    "not a directory."
                )
        except OSError as err:
            raise CLIError(
                f"Invalid index_dir '{target_index_dir}': {err}."
            ) from None

        print(f"Indexing '{target_corpus}' (max_chunk_size={chunk_size})...")
        bm25_index = BM25Index()

        files = [f for f in target_corpus.rglob("*") if f.is_file()]
        valid_files = [
            f for f in files if f.suffix.lower() in self.allowed_exts
        ]

        if not valid_files:
            raise CLIError("No valid files found to index.")

        cwd_resolved = Path.cwd().resolve()
        skipped_files = 0
        for file_path in tqdm(valid_files, desc="Indexing Files"):
            try:
                text = file_path.read_text(encoding="utf-8")
                chunks = chunk_text(
                    text, file_path.suffix.lower(), chunk_size, overlap
                )
                # stored_path = file_path.as_posix()
                file_resolved = file_path.resolve()
                if file_resolved.is_relative_to(cwd_resolved):
                    stored_path = file_resolved.relative_to(
                        cwd_resolved
                    ).as_posix()
                else:
                    stored_path = file_path.as_posix()

                for start, end, chunk_str in chunks:
                    chunk_id = f"{stored_path}_{start}_{end}"
                    bm25_index.add_chunk(
                        chunk_id, chunk_str, start, end, stored_path
                    )

            except (OSError, UnicodeDecodeError):
                skipped_files += 1

        if skipped_files:
            self._warn(
                f"Skipped {skipped_files} unreadable or non-UTF-8 file(s)."
            )

        if not bm25_index.doc_lengths:
            raise CLIError("Indexing produced zero chunks. Nothing saved.")

        print("Calculating BM25/IDF statistics...")
        bm25_index.build()

        out_path = target_index_dir / "bm25_index.json"
        try:
            bm25_index.save(out_path)
        except OSError as err:
            raise CLIError(
                f"Failed to save index to '{out_path}': {err}."
            ) from None

        print(f"Index successfully saved to '{out_path}'.")

    def search(
        self,
        query: Any = None,
        k: int | None = None,
        index_dir: str | None = None,
    ) -> None:
        """Return top-k sources for a single query."""
        query_str = self._validate_query(query)
        top_k = self._validate_positive_int(
            k, int(self.cfg.get("default_top_k")), "k"
        )
        target_index_dir = self._resolve_path(
            index_dir, self.index_dir, "index_dir"
        )
        bm25_index = self._load_index_safely(target_index_dir)

        if not tokenize(query_str):
            raise CLIError("Query contains no valid searchable tokens.")

        k1 = float(self.cfg.get("bm25_k1"))
        b = float(self.cfg.get("bm25_b"))

        try:
            results = search_bm25(
                query_str, bm25_index, top_k=top_k, k1=k1, b=b
            )
        except Exception as err:
            raise CLIError(f"Search failed: {err}") from None

        if not results:
            print("No matching context found.")
            return

        for rank, (chunk_id, score) in enumerate(results, 1):
            meta = bm25_index.chunk_metadata.get(chunk_id, {})
            file_path = meta.get("file_path", "Unknown")
            start = meta.get("first_character_index", 0)
            end = meta.get("last_character_index", 0)
            print(
                f"[{rank}] Score: {score:.4f} | "
                f"File: {file_path} ({start}-{end})"
            )

    def search_dataset(
        self,
        dataset_path: str | None = None,
        k: int | None = None,
        save_directory: str | None = None,
        index_dir: str | None = None,
    ) -> None:
        """Run search over a dataset and write StudentSearchResults JSON."""
        if dataset_path is None:
            raise CLIError("'dataset_path' is required.")
        if save_directory is None:
            raise CLIError("'save_directory' is required.")

        ds_path = self._resolve_path(dataset_path, Path(), "dataset_path")
        out_dir = self._resolve_path(save_directory, Path(), "save_directory")
        top_k = self._validate_positive_int(
            k, int(self.cfg.get("default_top_k")), "k"
        )
        target_index_dir = self._resolve_path(
            index_dir, self.index_dir, "index_dir"
        )
        bm25_index = self._load_index_safely(target_index_dir)

        out_file = run_search_dataset(
            cfg=self.cfg,
            index=bm25_index,
            dataset_path=ds_path,
            save_directory=out_dir,
            top_k=top_k,
            err_cls=CLIError,
        )
        print(f"Saved student_search_results to '{out_file}'.")

    def answer(
        self,
        query: Any = None,
        k: int | None = None,
        corpus_path: str | None = None,
        index_dir: str | None = None,
    ) -> None:
        """Answer a single query based on retrieved context."""
        query_str = self._validate_query(query)
        top_k = self._validate_positive_int(
            k, int(self.cfg.get("default_top_k")), "k"
        )

        target_corpus = self._resolve_path(
            corpus_path, self.corpus_path, "corpus_path"
        )
        self._validate_dir(target_corpus, "Corpus directory")

        target_index_dir = self._resolve_path(
            index_dir, self.index_dir, "index_dir"
        )
        bm25_index = self._load_index_safely(target_index_dir)

        if not tokenize(query_str):
            self._warn("Query contains no valid searchable tokens.")
            print("I cannot answer this based on the provided context.")
            return

        print(f"Searching index for top {top_k} contexts...")
        k1 = float(self.cfg.get("bm25_k1"))
        b = float(self.cfg.get("bm25_b"))

        try:
            results = search_bm25(
                query_str, bm25_index, top_k=top_k, k1=k1, b=b
            )
        except Exception as err:
            raise CLIError(f"Search failed: {err}") from None

        max_chars = int(self.cfg.get("max_context_chars"))
        try:
            context = build_context_string(
                results, bm25_index, target_corpus, max_chars
            )
        except ContextBuildError as err:
            self._warn(str(err))
            print("I cannot answer this based on the provided context.")
            return

        # Lazy import to avoid PyTorch startup lag on index/search commands
        from src.generation.generator import LocalGenerator

        print("Generating answer via local LLM...")
        try:
            generator = LocalGenerator(
                model_id=str(self.cfg.get("model_id"))
            )
            answer_text = generator.generate_answer(query_str, context)
        except Exception as err:
            raise CLIError(f"Answer generation failed: {err}") from None

        print("\n--- Final Answer ---")
        print(answer_text)

    def answer_dataset(
        self,
        student_search_results_path: str | None = None,
        save_directory: str | None = None,
        corpus_path: str | None = None,
        index_dir: str | None = None,
    ) -> None:
        """Generate answers for a dataset and write JSON output."""
        if student_search_results_path is None:
            raise CLIError("'student_search_results_path' is required.")
        if save_directory is None:
            raise CLIError("'save_directory' is required.")

        res_path = self._resolve_path(
            student_search_results_path,
            Path(),
            "student_search_results_path",
        )
        out_dir = self._resolve_path(save_directory, Path(), "save_directory")
        target_corpus = self._resolve_path(
            corpus_path, self.corpus_path, "corpus_path"
        )
        self._validate_dir(target_corpus, "Corpus directory")

        target_index_dir = self._resolve_path(
            index_dir, self.index_dir, "index_dir"
        )
        bm25_index = self._load_index_safely(target_index_dir)

        out_file = run_answer_dataset(
            cfg=self.cfg,
            index=bm25_index,
            corpus_path=target_corpus,
            results_path=res_path,
            save_directory=out_dir,
            warn_fn=self._warn,
            err_cls=CLIError,
        )
        print(f"Saved student_search_results_and_answer to '{out_file}'.")


def main() -> None:
    """Entry point for CLI with top-level error boundary."""
    try:
        fire.Fire(Fire_CLI)
    except CLIError as err:
        print(f"Error: {err}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nOperation cancelled by user.", file=sys.stderr)
        sys.exit(130)


if __name__ == "__main__":
    main()
