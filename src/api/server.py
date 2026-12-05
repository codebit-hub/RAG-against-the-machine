"""
Local HTTP API and responsive web UI server for the RAG pipeline.
Built with FastAPI and Uvicorn using a zero-global-state factory pattern.
"""

import sys
from pathlib import Path
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from src.config import ConfigManager
from src.generation.prompts import ContextBuildError, build_context_string
from src.generation.registry import LLMRegistry
from src.indexing.idf import BM25Index
from src.indexing.tokenizer import tokenize
from src.indexing.vector_index import (
    SemanticEmbedder,
    VectorIndex,
    VectorIndexError,
)
from src.retrieval.cache import IndexCache, QueryCache
from src.retrieval.hybrid import search_hybrid
from src.retrieval.query_expansion import QueryExpander
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.search import search_bm25


def _validate_clean_text(value: str) -> str:
    """Reject blank strings, null bytes, and control characters."""

    cleaned = value.strip()
    if not cleaned:
        raise ValueError("Query cannot be empty or whitespace-only.")
    if "\x00" in cleaned or any(ord(ch) < 32 for ch in cleaned):
        raise ValueError("Query contains null byte or control characters.")
    return cleaned


class SearchRequest(BaseModel):
    """Payload for POST /search."""

    query: str = Field(..., min_length=1)
    k: int = Field(default=5, ge=1, le=50)
    hybrid: bool = False
    expand: bool = False
    rerank: bool = False
    scope: Literal["all", "docs", "code"] = "all"
    lexical_weight: float = Field(default=0.75, ge=0.5, le=0.95)
    k1: float = Field(default=1.5, ge=0.5, le=3.0)
    b: float = Field(default=0.75, ge=0.0, le=1.0)
    use_cache: bool = True

    @field_validator("query")
    @classmethod
    def check_query(cls, v: str) -> str:
        """Validate query text."""
        return _validate_clean_text(v)


class SourceItem(BaseModel):
    """Single retrieved source span."""

    rank: int
    score: float
    file_path: str
    first_character_index: int
    last_character_index: int
    snippet: str = ""


class SearchResponse(BaseModel):
    """Response for POST /search."""

    query: str
    cached: bool
    results: list[SourceItem]


class AnswerRequest(BaseModel):
    """Payload for POST /answer."""

    query: str = Field(..., min_length=1)
    k: int = Field(default=5, ge=1, le=20)
    hybrid: bool = False
    expand: bool = False
    rerank: bool = False
    model: str = "local"
    scope: Literal["all", "docs", "code"] = "all"
    lexical_weight: float = Field(default=0.75, ge=0.5, le=0.95)
    k1: float = Field(default=1.5, ge=0.5, le=3.0)
    b: float = Field(default=0.75, ge=0.0, le=1.0)
    use_cache: bool = True
    max_context_chars: int = Field(default=2000, ge=500, le=8000)

    @field_validator("query")
    @classmethod
    def check_query(cls, v: str) -> str:
        """Validate query text."""
        return _validate_clean_text(v)


class AnswerResponse(BaseModel):
    """Response for POST /answer."""

    query: str
    model: str
    answer: str
    sources: list[SourceItem]


class ModelInfo(BaseModel):
    """Descriptor for an available LLM backend."""

    id: str
    label: str


class ModelsResponse(BaseModel):
    """Response for GET /models."""

    models: list[ModelInfo]


class HealthResponse(BaseModel):
    """Response for GET /health."""

    status: str
    index_dir: str
    total_chunks: int


class RAGService:
    """Stateful service holding warm indexes, caches, and LLM registry."""

    def __init__(
        self,
        cfg: ConfigManager,
        corpus_path: Path,
        index_dir: Path,
    ) -> None:
        """Initializes service with configuration and corpus/index paths."""

        self.cfg = cfg
        self.corpus_path = corpus_path
        self.index_dir = index_dir
        self.index_cache = IndexCache()
        self.query_cache = QueryCache(index_dir / "query_cache.json")
        self.expander = QueryExpander()
        self.registry = LLMRegistry(str(cfg.get("model_id")), cfg=cfg)
        self._semantic_pair: (
            tuple[VectorIndex, SemanticEmbedder] | None
        ) = None
        self._semantic_checked = False

    def _get_bm25(self) -> BM25Index:
        """Load BM25Index through the warm in-memory/disk cache."""

        try:
            return self.index_cache.load_bm25(self.index_dir)

        except Exception as err:
            raise HTTPException(
                status_code=503,
                detail=f"Index unavailable: {err}",
            ) from None

    def _get_semantic(
        self,
    ) -> tuple[VectorIndex, SemanticEmbedder] | None:
        """Lazily load VectorIndex and embedder once per server lifetime."""

        if self._semantic_checked:
            return self._semantic_pair

        self._semantic_checked = True
        try:
            v_index = VectorIndex.load(self.index_dir)
            model_name = (
                v_index.model_name
                or str(self.cfg.get("embed_model_name"))
            )
            embedder = SemanticEmbedder(model_name=model_name)
            self._semantic_pair = (v_index, embedder)

        except (VectorIndexError, OSError, RuntimeError) as err:
            print(
                f"Warning: Semantic index unavailable ({err}). "
                "Falling back to lexical BM25.",
                file=sys.stderr,
            )
            self._semantic_pair = None

        return self._semantic_pair

    def _read_snippet(
        self, file_path: str, start: int, end: int
    ) -> str:
        """Read a short preview snippet for a retrieved span."""

        if not file_path or "\x00" in file_path:
            return ""

        target = Path(file_path)

        if not target.exists():
            target = self.corpus_path / file_path

        if not target.is_file():
            print(
                f"Warning: Source file '{file_path}' is missing or removed; "
                "no grounded answer can be provided for it.",
                file=sys.stderr,
            )
            return ""

        try:
            # Safely reads text and returns at most 360 characters.
            content = target.read_text(encoding="utf-8", errors="replace")
            return content[start:end + 1][:360].strip()

        except OSError:
            return ""

    @staticmethod
    def _matches_scope(file_path: str, scope: str) -> bool:
        """Return True if file_path matches the requested scope filter."""

        # all accepts every file.
        if scope == "all":
            return True

        # docs accepts Markdown, reStructuredText, and text files.
        is_doc = Path(file_path).suffix.lower() in {".md", ".rst", ".txt"}

        # code accepts all non-document file types.
        return is_doc if scope == "docs" else not is_doc

    def _run_retrieval(
        self,
        query: str,
        top_k: int,
        hybrid: bool,
        expand: bool,
        rerank: bool = False,
        scope: str = "all",
        lexical_weight: float = 0.75,
        k1: float = 1.5,
        b: float = 0.75,
        use_cache: bool = True,
    ) -> tuple[list[tuple[str, float]], BM25Index, bool]:
        """Execute lexical or hybrid retrieval with optional caching."""

        if top_k <= 0:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"'k' must be > 0 (got {top_k}). "
                    "Operation is not possible."
                ),
            )

        bm25_index = self._get_bm25()
        cleaned = query.strip()
        if not cleaned or not tokenize(cleaned):
            return [], bm25_index, False

        hybrid_method = str(self.cfg.get("hybrid_method"))
        sig = IndexCache.file_signature(
            self.index_dir / "bm25_index.json"
        )
        scoped_sig = (
            f"{sig}|{scope}|{lexical_weight:.2f}|{rerank}|{hybrid_method}"
        )
        key = self.query_cache.make_key(
            cleaned, top_k, hybrid, expand, k1, b, scoped_sig
        )
        if use_cache:
            cached = self.query_cache.get(key)
            if cached is not None:
                return cached, bm25_index, True

        search_q = self.expander.expand(cleaned) if expand else cleaned
        sem_pair = self._get_semantic() if hybrid else None
        fetch_k = (
            min(max(top_k * 5, 25), 100)
            if (scope != "all" or rerank)
            else top_k
        )

        if sem_pair is not None:
            v_index, embedder = sem_pair
            sem_weight = round(1.0 - lexical_weight, 4)
            hits = search_hybrid(
                search_q,
                bm25_index,
                v_index,
                embedder,
                k=fetch_k,
                lexical_weight=lexical_weight,
                semantic_weight=sem_weight,
                k1=k1,
                b=b,
                method=hybrid_method,
            )
        else:
            hits = search_bm25(
                search_q, bm25_index, top_k=fetch_k, k1=k1, b=b
            )

        if scope != "all":
            filtered: list[tuple[str, float]] = []
            for cid, score in hits:
                meta = bm25_index.chunk_metadata.get(cid, {})
                f_path = str(meta.get("file_path", ""))
                if self._matches_scope(f_path, scope):
                    filtered.append((cid, score))
                if len(filtered) >= (25 if rerank else top_k):
                    break
            hits = filtered

        if rerank and hits:
            hits = CrossEncoderReranker().rerank(
                cleaned,
                hits,
                bm25_index,
                top_k=top_k,
                corpus_path=self.corpus_path,
            )

        if use_cache:
            self.query_cache.set(key, hits)
        return hits, bm25_index, False

    def _format_sources(
        self,
        hits: list[tuple[str, float]],
        bm25_index: BM25Index,
    ) -> list[SourceItem]:
        """Convert raw (chunk_id, score) hits into SourceItem models."""

        items: list[SourceItem] = []
        for rank, (chunk_id, score) in enumerate(hits, start=1):
            meta = bm25_index.chunk_metadata.get(chunk_id, {})
            f_path = str(meta.get("file_path", "Unknown"))
            start = int(meta.get("first_character_index", 0))
            end = int(meta.get("last_character_index", 0))
            items.append(
                SourceItem(
                    rank=rank,
                    score=round(score, 4),
                    file_path=f_path,
                    first_character_index=start,
                    last_character_index=end,
                    snippet=self._read_snippet(f_path, start, end),
                )
            )
        return items

    def search(self, req: SearchRequest) -> SearchResponse:
        """Handle POST /search."""

        hits, bm25_index, was_cached = self._run_retrieval(
            req.query,
            req.k,
            req.hybrid,
            req.expand,
            rerank=req.rerank,
            scope=req.scope,
            lexical_weight=req.lexical_weight,
            k1=req.k1,
            b=req.b,
            use_cache=req.use_cache,
        )
        return SearchResponse(
            query=req.query.strip(),
            cached=was_cached,
            results=self._format_sources(hits, bm25_index),
        )

    def answer(self, req: AnswerRequest) -> AnswerResponse:
        """Handle POST /answer."""

        hits, bm25_index, _ = self._run_retrieval(
            req.query,
            req.k,
            req.hybrid,
            req.expand,
            rerank=req.rerank,
            scope=req.scope,
            lexical_weight=req.lexical_weight,
            k1=req.k1,
            b=req.b,
            use_cache=req.use_cache,
        )

        sources = self._format_sources(hits, bm25_index)

        if not hits:
            return AnswerResponse(
                query=req.query.strip(),
                model=req.model,
                answer=(
                    "I cannot answer this based on the provided context."
                ),
                sources=[],
            )

        try:
            context = build_context_string(
                hits,
                bm25_index,
                self.corpus_path,
                req.max_context_chars,
            )
            answer_text, used_model = (
                self.registry.generate_with_fallback(
                    req.model, req.query.strip(), context
                )
            )

        except (ContextBuildError, ValueError) as err:
            raise HTTPException(status_code=400, detail=str(err)) from None

        except Exception as err:
            raise HTTPException(
                status_code=500, detail=f"Generation failed: {err}"
            ) from None

        return AnswerResponse(
            query=req.query.strip(),
            model=used_model,
            answer=answer_text,
            sources=sources,
        )


def create_app(
    cfg: ConfigManager,
    corpus_path: Path,
    index_dir: Path,
) -> FastAPI:
    """Build and configure the FastAPI application."""

    # Instantiates one RAGService per app.
    # Defines FastAPI metadata and the web UI file path.
    service = RAGService(cfg, corpus_path, index_dir)
    app = FastAPI(title="RAG Against The Machine API", version="1.0.0")
    static_index = Path(__file__).parent / "static" / "index.html"

    # root: serves index.html or returns 404.
    @app.get("/", response_class=FileResponse)
    def root() -> FileResponse:
        if not static_index.exists():
            raise HTTPException(
                status_code=404, detail="Web UI not found."
            )
        return FileResponse(static_index)

    # /health: reports index status and chunk count.
    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        bm25_index = service._get_bm25()
        return HealthResponse(
            status="ok",
            index_dir=str(index_dir),
            total_chunks=len(bm25_index.chunk_metadata),
        )

    # /models: lists available LLM models.
    @app.get("/models", response_model=ModelsResponse)
    def models() -> ModelsResponse:
        items = [ModelInfo(**m) for m in service.registry.list_models()]
        return ModelsResponse(models=items)

    # /search: executes the search handler.
    @app.post("/search", response_model=SearchResponse)
    def search_endpoint(req: SearchRequest) -> SearchResponse:
        return service.search(req)

    # /answer: executes the answer handler.
    @app.post("/answer", response_model=AnswerResponse)
    def answer_endpoint(req: AnswerRequest) -> AnswerResponse:
        return service.answer(req)

    return app


def run_server(
    cfg: ConfigManager,
    corpus_path: Path,
    index_dir: Path,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> None:
    """Start the local Uvicorn HTTP server."""

    # Creates the app from the supplied configuration and paths.
    # Runs it on the requested host and port, defaulting to 127.0.0.1:8000.
    app = create_app(cfg, corpus_path, index_dir)
    uvicorn.run(app, host=host, port=port)
