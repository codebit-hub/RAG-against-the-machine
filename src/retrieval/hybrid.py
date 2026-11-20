"""
Hybrid retrieval combining BM25 lexical search and dense vector search
via Reciprocal Rank Fusion (RRF).
"""

from src.indexing.idf import BM25Index
from src.indexing.vector_index import SemanticEmbedder, VectorIndex
from src.retrieval.search import search_bm25


def reciprocal_rank_fusion(
    lexical_results: list[tuple[str, float]],
    semantic_results: list[tuple[str, float]],
    k: int = 5,
    rrf_k: int = 60,
    lexical_weight: float = 0.5,
    semantic_weight: float = 0.5,
) -> list[tuple[str, float]]:
    """
    Fuse two ranked (chunk_id, score) lists using Reciprocal Rank Fusion.

    Args:
        lexical_results: Ranked BM25 results.
        semantic_results: Ranked cosine-similarity results.
        k: Maximum number of fused results to return.
        rrf_k: Smoothing constant (standard default is 60).
        lexical_weight: Weight for lexical rank contribution.
        semantic_weight: Weight for semantic rank contribution.

    Returns:
        Top-k (chunk_id, fused_score) pairs sorted descending.
    """
    if k <= 0:
        return []

    fused_scores: dict[str, float] = {}

    for rank, (chunk_id, _) in enumerate(lexical_results, start=1):
        fused_scores[chunk_id] = (
            fused_scores.get(chunk_id, 0.0)
            + lexical_weight / (rrf_k + rank)
        )

    for rank, (chunk_id, _) in enumerate(semantic_results, start=1):
        fused_scores[chunk_id] = (
            fused_scores.get(chunk_id, 0.0)
            + semantic_weight / (rrf_k + rank)
        )

    ranked = sorted(
        fused_scores.items(), key=lambda item: item[1], reverse=True
    )
    return ranked[:k]


def search_hybrid(
    query: str,
    bm25_index: BM25Index,
    vector_index: VectorIndex,
    embedder: SemanticEmbedder,
    k: int = 5,
    rrf_k: int = 60,
    lexical_weight: float = 0.85,
    semantic_weight: float = 0.15,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[str, float]]:
    """
    Run lexical BM25 and semantic vector search, then fuse with RRF.

    Fetches a deeper candidate pool from each retriever before fusion
    so relevant chunks ranked just outside top-k can still surface.
    """
    if k <= 0 or not query.strip():
        return []

    pool_k = max(k * 3, 20)
    lexical_hits = search_bm25(
        query, bm25_index, top_k=pool_k, k1=k1, b=b
    )
    semantic_hits = vector_index.search(query, embedder, k=pool_k)

    return reciprocal_rank_fusion(
        lexical_results=lexical_hits,
        semantic_results=semantic_hits,
        k=k,
        rrf_k=rrf_k,
        lexical_weight=lexical_weight,
        semantic_weight=semantic_weight,
    )


def main() -> None:
    """Standalone smoke test for Reciprocal Rank Fusion."""
    lex = [("doc_a_0_100", 12.4), ("doc_b_0_100", 9.1), ("doc_c_0_100", 4.0)]
    sem = [("doc_b_0_100", 0.89), ("doc_d_0_100", 0.84), ("doc_a_0_100", 0.72)]
    fused = reciprocal_rank_fusion(lex, sem, k=3)
    for cid, score in fused:
        print(f"{cid}: {score:.6f}")


if __name__ == "__main__":
    main()
