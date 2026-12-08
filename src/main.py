"""
Master CLI Orchestrator for the RAG Pipeline.
Enhanced by externalized config.json default parameterization.
Exposes index, search, search_dataset, answer, answer_dataset, and evaluate.
Handles edge cases gracefully without exposing Python tracebacks.
Handles degenerate inputs and I/O errors gracefully without tracebacks.
"""

import json
import sys
import fire
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.config import ConfigManager
from src.indexing.tokenizer import tokenize
from src.indexing.idf import BM25Index, IndexCorruptionError

from src.retrieval.search import search_bm25
from src.indexing.indexer import build_index
from src.dataset_runner import run_answer_dataset, run_search_dataset
from src.evaluator import evaluate_search_results
from src.generation.prompts import build_context_string, ContextBuildError
from src.retrieval.cache import IndexCache, QueryCache

# FIX: Defer torch/transformers-backed imports to TYPE_CHECKING so mandatory
# BM25-only CLI invocations have fast cold start.
if TYPE_CHECKING:
    from src.indexing.vector_index import SemanticEmbedder, VectorIndex


class CLIError(Exception):
    """Raised on recoverable CLI errors so methods remain unit-testable."""


class Fire_CLI:
    """CLI for RAG pipeline."""

    def __init__(self, config_path: str | None = None) -> None:
        """Initialize configuration and load safe defaults."""

        # Loading and validating config defaults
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
                raise CLIError(
                    f"Config file '{resolved}' not found."
                    " Using defaults.")

            self.cfg.load(str(resolved))

        else:
            self.cfg.load("config.json")

        # Establishing default data
        self.corpus_path = Path(
            str(self.cfg.get("default_corpus_path"))
        ).expanduser()

        self.index_dir = Path(
            str(self.cfg.get("default_index_dir"))
        ).expanduser()

        self.allowed_exts: set[str] = {
            ext.lower() for ext in self.cfg.get("allowed_extensions")
        }

        # Cached index object for later loading of BM52Index
        self.index_cache = IndexCache()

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

        if "\x00" in cleaned or any(ord(ch) < 32 for ch in cleaned):
            raise CLIError(
                f"Invalid '{name}': contains null byte or control characters."
            )

        if len(cleaned) > 4096:
            raise CLIError(
                f"Invalid '{name}': path exceeds 4096 characters."
            )

        return Path(cleaned).expanduser()

    def _resolve_index_dir(self, index_dir: Any) -> Path:
        """Sanitize index_dir and fall back to config default with warning."""

        if index_dir is None:
            return self.index_dir

        if not isinstance(index_dir, str):
            self._warn(
                f"Invalid 'index_dir': expected path string. "
                f"Using default '{self.index_dir}'."
            )
            return self.index_dir

        cleaned = index_dir.strip()
        if not cleaned:
            self._warn(
                f"'index_dir' cannot be empty. "
                f"Using default '{self.index_dir}'."
            )
            return self.index_dir

        if "\x00" in cleaned or any(ord(ch) < 32 for ch in cleaned):
            self._warn(
                "Invalid 'index_dir': contains null byte or control chars. "
                f"Using default '{self.index_dir}'."
            )
            return self.index_dir

        if len(cleaned) > 4096:
            self._warn(
                "Invalid 'index_dir': path exceeds 4096 characters. "
                f"Using default '{self.index_dir}'."
            )
            return self.index_dir

        candidate = Path(cleaned).expanduser()
        try:
            if candidate.exists() and not candidate.is_dir():
                self._warn(
                    f"Index path '{candidate}' is a file, not a directory. "
                    f"Using default '{self.index_dir}'."
                )
                return self.index_dir
        except OSError as err:
            self._warn(
                f"Invalid 'index_dir' '{candidate}' ({err}). "
                f"Using default '{self.index_dir}'."
            )
            return self.index_dir

        return candidate

    def _validate_index_output_dir(
        self,
        path: Path,
        default: Path,
    ) -> Path:
        """Ensure index output dir exists and is writable, else fall back."""

        try:
            if path.exists() and not path.is_dir():
                if path != default:
                    self._warn(
                        f"Index path '{path}' is a file, not a directory. "
                        f"Using default '{default}'."
                    )
                    return default
                raise CLIError(
                    f"Default index path '{default}' is a file, "
                    "not a directory."
                )

            path.mkdir(parents=True, exist_ok=True)
            probe = path / ".rag_write_probe"
            probe.touch(exist_ok=True)
            probe.unlink()
            return path

        except OSError as err:
            if path != default:
                self._warn(
                    f"Index directory '{path}' is unusable ({err}). "
                    f"Using default '{default}'."
                )
                return default
            raise CLIError(
                f"Default index directory '{default}' cannot be written to: "
                f"{err}."
            ) from None

    def _validate_dir(self, path: Path, label: str) -> None:
        """Verify directory exists without leaking OS path error."""

        try:
            exists = path.exists() and path.is_dir()

        except OSError as err:
            raise CLIError(f"Invalid {label} '{path}': {err}.") from None

        if not exists:
            raise CLIError(f"{label} '{path}' not found.")

    def _validate_file(self, path: Path, label: str) -> None:
        """Verify regular file exists without leaking OS path error."""

        try:
            exists = path.exists() and path.is_file()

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

        if isinstance(value, str):
            try:
                value = int(value.strip())

            except ValueError:
                value = None
                # self._warn(
                #     f"'{name}' isn't valid. Using default ({default}).")
                # return default

        if isinstance(value, bool) or not isinstance(value, int):
            self._warn(
                f"'{name}' must be an integer. Using default ({default})."
            )
            return default

        if value <= 0:
            self._warn(f"'{name}' must be > 0. Using default ({default}).")
            return default

        return value

    def _validate_k(self, value: Any) -> int | None:
        """Validate top-k; warn and return None when k <= 0 to abort."""

        default = int(self.cfg.get("default_top_k"))

        if value is None:
            return default

        if isinstance(value, str):
            try:
                value = int(value.strip())
            except ValueError:
                value = None

        if isinstance(value, bool) or not isinstance(value, int):
            self._warn(
                f"'k' must be an integer. Using default ({default})."
            )
            return default

        if value <= 0:
            self._warn(
                f"'k' must be > 0 (got {value}). "
                "Operation is not possible; aborting retrieval."
            )
            return None

        return value

    def _validate_bool(self, value: Any, default: bool, name: str) -> bool:
        """Ensure CLI boolean flags are valid, falling back to config."""

        if value is None:
            return default

        if isinstance(value, bool):
            return value

        self._warn(f"'{name}' must be a boolean. Using default ({default}).")
        return default

    def _warn_missing_source_files(
        self,
        hits: list[tuple[str, float]],
        bm25_index: BM25Index,
        corpus_path: Path,
    ) -> None:
        """Warn on stderr if any retrieved source file is missing on disk."""

        seen: set[str] = set()
        for chunk_id, _ in hits:
            meta = bm25_index.chunk_metadata.get(chunk_id, {})
            raw_path = str(meta.get("file_path", "")).strip()
            if not raw_path or raw_path in seen:
                continue
            seen.add(raw_path)

            candidate = Path(raw_path)
            exists = candidate.is_file()
            if not exists and not candidate.is_absolute():
                exists = (corpus_path / candidate).is_file()
            if not exists:
                self._warn(
                    f"Source file '{raw_path}' is missing or removed; "
                    "no grounded answer can be provided for it."
                )

    def _load_index_safely(self, index_dir: Path) -> BM25Index:
        """Load index and catch corruption or I/O errors."""

        index_path = index_dir / "bm25_index.json"

        try:
            return self.index_cache.load_bm25(index_dir)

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

    def _load_semantic(
        self, index_dir: Path
    ) -> "tuple[VectorIndex, SemanticEmbedder] | None":
        """Load VectorIndex and SemanticEmbedder"""

        # FIX: Lazy-import semantic stack only when hybrid/semantic is active.
        from src.indexing.vector_index import (
            SemanticEmbedder,
            VectorIndex,
            VectorIndexError,
        )

        try:
            # Loading vector embedding for cosine sim scores
            v_index = VectorIndex.load(index_dir)
            model_name = (
                v_index.model_name
                or str(self.cfg.get("embed_model_name"))
            )

            # Loading model for semantic inference
            embedder = SemanticEmbedder(model_name=model_name)
            return v_index, embedder

        except (VectorIndexError, OSError, RuntimeError) as err:
            self._warn(
                f"Semantic index unavailable ({err}). "
                "Falling back to lexical BM25."
            )
            return None

    def index(
        self,
        max_chunk_size: int | None = None,
        corpus_path: str | None = None,
        index_dir: str | None = None,
        semantic: bool | None = None,
    ) -> None:
        """Ingest corpus files and build or update the BM25 index."""

        use_semantic = self._validate_bool(
            semantic, bool(self.cfg.get("semantic")), "semantic"
        )

        # Validate inputs
        chunk_size = self._validate_positive_int(
            max_chunk_size,
            int(self.cfg.get("default_max_chunk_size")),
            "max_chunk_size",
        )

        overlap = int(self.cfg.get("chunk_overlap"))
        if overlap >= chunk_size:
            self._warn(
                f"'overlap' ({overlap}) can't exceed "
                f"'max_chunk_size' ({max_chunk_size}). "
                "Using 0."
            )
            overlap = 0

        target_corpus = self._resolve_path(
            corpus_path, self.corpus_path, "corpus_path"
        )
        self._validate_dir(target_corpus, "Corpus directory")

        target_index_dir = self._resolve_index_dir(index_dir)
        target_index_dir = self._validate_index_output_dir(
            target_index_dir, self.index_dir
        )

        # Build index
        embed_model = str(self.cfg.get("embed_model_name"))
        build_index(
            repo_path=target_corpus,
            output_dir=target_index_dir,
            max_chunk_size=chunk_size,
            overlap=overlap,
            allowed_exts=self.allowed_exts,
            warn_fn=self._warn,
            err_cls=CLIError,
            build_semantic=use_semantic,
            embed_model_name=embed_model,
            config=self.cfg.to_dict(),
        )

    def search(
        self,
        query: str = "",
        k: int | None = None,
        index_dir: str | None = None,
        hybrid: bool | None = None,
        expand: bool | None = None,
        rerank: bool | None = None,
    ) -> None:
        """Return top-k sources for a single query."""

        # Validates inputs
        query_str = self._validate_query(query)
        top_k = self._validate_k(k)
        if top_k is None:
            return
        use_hybrid = self._validate_bool(
            hybrid, bool(self.cfg.get("hybrid")), "hybrid"
        )
        use_expand = self._validate_bool(
            expand, bool(self.cfg.get("expand")), "expand"
        )
        use_rerank = self._validate_bool(
            rerank, bool(self.cfg.get("rerank")), "rerank"
        )
        target_index_dir = self._resolve_index_dir(index_dir)

        # Load BM25Index
        bm25_index = self._load_index_safely(target_index_dir)

        # Rejects queries containing no usable searchable tokens.
        if not tokenize(query_str):
            raise CLIError("Query contains no valid searchable tokens.")

        k1 = float(self.cfg.get("bm25_k1"))
        b = float(self.cfg.get("bm25_b"))
        lexical_weight = float(self.cfg.get("lexical_weight"))
        semantic_weight = round(1.0 - lexical_weight, 4)
        hybrid_method = str(self.cfg.get("hybrid_method"))

        # Expands query if expand=True
        if use_expand:
            # FIX: Lazy-import QueryExpander only when expand=True.
            from src.retrieval.query_expansion import QueryExpander

            search_query = QueryExpander().expand(query_str)
        else:
            search_query = query_str

        # Generates an index fingerprint,
        # so cached results are invalidated after index changes.
        index_sig = IndexCache.file_signature(
            target_index_dir / "bm25_index.json"
        )
        full_sig = (
            f"{index_sig}|{use_rerank}|{hybrid_method}|{lexical_weight:.2f}"
        )

        # Opens the JSON-based query-result cache.
        q_cache = QueryCache(target_index_dir / "query_cache.json")

        # Builds a cache key incorporating query, options,
        # BM25 settings, and index signature.
        cache_key = q_cache.make_key(
            query_str, top_k, use_hybrid, use_expand, k1, b, full_sig
        )

        # Attempts to reuse previously computed search results.
        cached_results = q_cache.get(cache_key)
        fetch_k = max(top_k, 25) if use_rerank else top_k

        try:
            if cached_results is not None:
                results = cached_results
            else:
                # Combines lexical and semantic ranking for the query.
                semantic_pair = (
                    self._load_semantic(target_index_dir)
                    if use_hybrid
                    else None
                )
                if semantic_pair is not None:
                    # FIX: Lazy-import search_hybrid only when hybrid=True.
                    from src.retrieval.hybrid import search_hybrid

                    v_index, embedder = semantic_pair
                    results = search_hybrid(
                        search_query,
                        bm25_index,
                        v_index,
                        embedder,
                        k=fetch_k,
                        lexical_weight=lexical_weight,
                        semantic_weight=semantic_weight,
                        k1=k1,
                        b=b,
                        method=hybrid_method,
                    )
                else:
                    # Falls back to lexical retrieval.
                    results = search_bm25(
                        search_query, bm25_index, top_k=fetch_k, k1=k1, b=b
                    )
                if use_rerank and results:
                    # FIX: Lazy-import CrossEncoderReranker only when needed.
                    from src.retrieval.reranker import CrossEncoderReranker

                    results = CrossEncoderReranker().rerank(
                        query_str,
                        results,
                        bm25_index,
                        top_k=top_k,
                        corpus_path=self.corpus_path,
                    )
                # Stores newly generated results in the query cache
                q_cache.set(cache_key, results)

        except Exception as err:
            raise CLIError(f"Search failed: {err}") from None

        if not results:
            print("No matching context found.")
            return

        self._warn_missing_source_files(results, bm25_index, self.corpus_path)

        # Prints each ranked result with score and source location.
        # Counting starting from 1, not 0.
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
        hybrid: bool | None = None,
        expand: bool | None = None,
        rerank: bool | None = None,
    ) -> None:
        """Run search over a dataset and write StudentSearchResults JSON."""

        # Validates inputs
        if dataset_path is None:
            raise CLIError("'dataset_path' is required.")
        if save_directory is None:
            raise CLIError("'save_directory' is required.")

        ds_path = self._resolve_path(dataset_path, Path(), "dataset_path")
        out_dir = self._resolve_path(save_directory, Path(), "save_directory")
        self._validate_file(ds_path, "Dataset file")
        try:
            if out_dir.exists() and not out_dir.is_dir():
                raise CLIError(
                    f"Output path '{out_dir}' is a file, not a directory."
                )
        except OSError as err:
            raise CLIError(
                f"Invalid save_directory '{out_dir}': {err}.") from None
        top_k = self._validate_k(k)
        if top_k is None:
            return
        use_hybrid = self._validate_bool(
            hybrid, bool(self.cfg.get("hybrid")), "hybrid"
        )
        use_expand = self._validate_bool(
            expand, bool(self.cfg.get("expand")), "expand"
        )
        use_rerank = self._validate_bool(
            rerank, bool(self.cfg.get("rerank")), "rerank"
        )
        target_index_dir = self._resolve_index_dir(index_dir)

        # Loads lexical index
        bm25_index = self._load_index_safely(target_index_dir)

        # Loads vector embedding index
        semantic_pair = (
            self._load_semantic(target_index_dir) if use_hybrid else None
        )
        v_index, embedder = (
            semantic_pair if semantic_pair is not None else (None, None)
        )

        out_file = run_search_dataset(
            cfg=self.cfg,
            index=bm25_index,
            dataset_path=ds_path,
            save_directory=out_dir,
            top_k=top_k,
            err_cls=CLIError,
            vector_index=v_index,
            embedder=embedder,
            expand_query=use_expand,
            rerank=use_rerank,
        )
        print(f"Saved student_search_results to '{out_file}'.")

    def answer(
        self,
        query: Any = None,
        k: int | None = None,
        corpus_path: str | None = None,
        index_dir: str | None = None,
        hybrid: bool | None = None,
        expand: bool | None = None,
        rerank: bool | None = None,
        model: str | None = None,
        verbose: bool = False,
    ) -> None:
        """Answer a single query based on retrieved context."""

        query_str = self._validate_query(query)
        top_k = self._validate_k(k)
        if top_k is None:
            return
        use_hybrid = self._validate_bool(
            hybrid, bool(self.cfg.get("hybrid")), "hybrid"
        )
        use_expand = self._validate_bool(
            expand, bool(self.cfg.get("expand")), "expand"
        )
        use_rerank = self._validate_bool(
            rerank, bool(self.cfg.get("rerank")), "rerank"
        )

        default_model = str(self.cfg.get("default_model"))
        if model is None or not str(model).strip():
            if model is not None:
                self._warn(
                    f"'model' cannot be empty. "
                    f"Using default ({default_model})."
                )
            selected_model = default_model
        else:
            selected_model = str(model).strip()

        c_path = self._resolve_path(
            corpus_path, self.corpus_path, "corpus_path"
        )
        self._validate_dir(c_path, "Corpus directory")

        idx_dir = self._resolve_index_dir(index_dir)
        bm25_index = self._load_index_safely(idx_dir)

        # Validate tokenized query if its tokens are searchable
        if not tokenize(query_str):
            print("I cannot answer this based on the provided context.")
            return

        # Performs search
        print(f"Searching index for top {top_k} contexts...")

        if use_expand:
            # FIX: Lazy-import QueryExpander only when expand=True.
            from src.retrieval.query_expansion import QueryExpander

            search_q = QueryExpander().expand(query_str)
        else:
            search_q = query_str
        k1 = float(self.cfg.get("bm25_k1"))
        b = float(self.cfg.get("bm25_b"))
        lexical_weight = float(self.cfg.get("lexical_weight"))
        semantic_weight = round(1.0 - lexical_weight, 4)
        hybrid_method = str(self.cfg.get("hybrid_method"))
        fetch_k = max(top_k, 25) if use_rerank else top_k

        semantic_pair = (
            self._load_semantic(idx_dir) if use_hybrid else None
        )
        if semantic_pair is not None:
            # FIX: Lazy-import search_hybrid only when hybrid=True.
            from src.retrieval.hybrid import search_hybrid

            v_index, embedder = semantic_pair
            hits = search_hybrid(
                search_q,
                bm25_index,
                v_index,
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
                search_q, bm25_index, top_k=fetch_k, k1=k1, b=b
            )

        if use_rerank and hits:
            # FIX: Lazy-import CrossEncoderReranker only when rerank=True.
            from src.retrieval.reranker import CrossEncoderReranker

            hits = CrossEncoderReranker().rerank(
                query_str,
                hits,
                bm25_index,
                top_k=top_k,
                corpus_path=c_path,
            )

        if not hits:
            print("I cannot answer this based on the provided context.")
            return

        self._warn_missing_source_files(hits, bm25_index, c_path)

        # Outputs formatted results
        print("\nRetrieved Sources:")
        for rank, (chunk_id, score) in enumerate(hits, start=1):
            meta = bm25_index.chunk_metadata.get(chunk_id, {})
            f_path = meta.get("file_path", "unknown")
            start = meta.get("first_character_index", 0)
            end = meta.get("last_character_index", 0)
            print(f"[{rank}] Score: {score:.4f} | {f_path} ({start}-{end})")

        # Build context
        max_ctx = int(self.cfg.get("max_context_chars"))
        try:
            context = build_context_string(
                hits, bm25_index, c_path, max_ctx
            )
        except ContextBuildError as err:
            self._warn(str(err))
            print("I cannot answer this based on the provided context.")
            return

        # Output verbose or cleaned - final only answer
        if verbose:
            print(
                f"\n--- Full Context Sent to {selected_model} ---\n"
                f"{context}\n"
            )

        print(f"\nGenerating answer via {selected_model}...")

        try:
            from src.generation.registry import LLMRegistry

            registry = LLMRegistry(
                str(self.cfg.get("model_id")), cfg=self.cfg
            )

            answer_text, used_model = registry.generate_with_fallback(
                selected_model, query_str, context, verbose=bool(verbose)
            )

        except Exception as err:
            raise CLIError(f"Answer generation failed: {err}") from None

        if used_model != selected_model:
            print(f"[Fallback active — answered by: {used_model}]")

        print(f"\n{answer_text}\n")

    def answer_dataset(
        self,
        student_search_results_path: str | None = None,
        save_directory: str | None = None,
        corpus_path: str | None = None,
        index_dir: str | None = None,
        model: str | None = None,
    ) -> None:
        """Generate answers for a dataset and write JSON output."""

        # Validates inputs
        if student_search_results_path is None:
            raise CLIError("'student_search_results_path' is required.")

        if save_directory is None:
            raise CLIError("'save_directory' is required.")

        res_path = self._resolve_path(
            student_search_results_path,
            Path(),
            "student_search_results_path",
        )
        self._validate_file(res_path, "Search results file")

        out_dir = self._resolve_path(save_directory, Path(), "save_directory")

        target_corpus = self._resolve_path(
            corpus_path, self.corpus_path, "corpus_path"
        )

        self._validate_dir(target_corpus, "Corpus directory")

        target_index_dir = self._resolve_index_dir(index_dir)

        default_model = str(self.cfg.get("default_model"))
        if model is None or not str(model).strip():
            if model is not None:
                self._warn(
                    f"'model' cannot be empty. "
                    f"Using default ({default_model})."
                )
            selected_model = default_model
        else:
            selected_model = str(model).strip()

        # Loads lexical index
        bm25_index = self._load_index_safely(target_index_dir)

        # Generates answers and saves them into file
        out_file = run_answer_dataset(
            cfg=self.cfg,
            index=bm25_index,
            corpus_path=target_corpus,
            results_path=res_path,
            save_directory=out_dir,
            warn_fn=self._warn,
            err_cls=CLIError,
            model=selected_model,
        )
        print(f"Saved student_search_results_and_answer to '{out_file}'.")

    def evaluate(
        self,
        student_search_results_path: str | None = None,
        dataset_path: str | None = None,
        k: int | str | None = None,
        iou_threshold: float | str | None = None,
    ) -> None:
        """Report recall@k for search results against ground truth."""

        if student_search_results_path is None:
            raise CLIError("'student_search_results_path' is required.")

        if dataset_path is None:
            raise CLIError("'dataset_path' is required.")

        res_path = self._resolve_path(
            student_search_results_path,
            Path(),
            "student_search_results_path",
        )
        self._validate_file(res_path, "Search results file")

        ds_path = self._resolve_path(dataset_path, Path(), "dataset_path")
        self._validate_file(ds_path, "Dataset file")

        valid_k: int | None = None
        if k is not None:
            valid_k = self._validate_k(k)
            if valid_k is None:
                return

        default_iou = float(self.cfg.get("iou_threshold"))
        if iou_threshold is None:
            threshold = default_iou
        else:
            try:
                if isinstance(iou_threshold, bool):
                    raise ValueError("bool is not a valid float")
                threshold = float(iou_threshold)
            except (ValueError, TypeError):
                self._warn(
                    "'iou_threshold' must be a float in [0.0, 1.0]. "
                    f"Using default ({default_iou})."
                )
                threshold = default_iou

            if not (0.0 <= threshold <= 1.0):
                self._warn(
                    f"'iou_threshold' {threshold} out of [0.0, 1.0]. "
                    f"Using default ({default_iou})."
                )
                threshold = default_iou

        scores = evaluate_search_results(
            results_path=res_path,
            dataset_path=ds_path,
            err_cls=CLIError,
            warn_fn=self._warn,
            k=valid_k,
            iou_threshold=threshold,
        )

        print("Evaluation Results")
        print("=" * 40)
        summary = "  ".join(
            f"Recall@{cutoff}: {score:.3f}"
            for cutoff, score in scores.items()
        )
        print(summary)

    def serve(
        self,
        host: str = "127.0.0.1",
        port: int = 8000,
        corpus_path: str | None = None,
        index_dir: str | None = None,
    ) -> None:
        """Start the local HTTP API and web UI server."""

        # Validates inputs
        target_corpus = self._resolve_path(
            corpus_path, self.corpus_path, "corpus_path"
        )
        self._validate_dir(target_corpus, "Corpus directory")

        target_index_dir = self._resolve_index_dir(index_dir)
        self._validate_dir(target_index_dir, "Index directory")

        valid_port = self._validate_positive_int(port, 8000, "port")

        # Loads and runs web server
        from src.api.server import run_server

        run_server(
            cfg=self.cfg,
            corpus_path=target_corpus,
            index_dir=target_index_dir,
            host=str(host),
            port=valid_port,
        )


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
