"""
Hybrid retrieval combining BM25 lexical search and dense vector search
via Reciprocal Rank Fusion (RRF).
"""
import numpy as np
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
    lexical_weight: float = 0.75,
    semantic_weight: float = 0.25,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[str, float]]:
    """
    Rerank-first hybrid retrieval: fetch a BM25 candidate pool and
    rerank it by blending normalized BM25 scores with cosine similarity.
    """
    _ = rrf_k
    if k <= 0 or not query.strip():
        return []

    pool_k = max(k * 5, 50)
    lexical_hits = search_bm25(
        query, bm25_index, top_k=pool_k, k1=k1, b=b
    )
    if not lexical_hits:
        return []

    if vector_index.embeddings.size == 0 or not vector_index.chunk_ids:
        return lexical_hits[:k]

    q_vec = embedder.encode([query], batch_size=1, show_progress=False)
    if q_vec.size == 0:
        return lexical_hits[:k]

    id_to_idx: dict[str, int] = {
        cid: idx for idx, cid in enumerate(vector_index.chunk_ids)
    }
    max_bm25 = max(score for _, score in lexical_hits)
    min_bm25 = min(score for _, score in lexical_hits)
    span = max_bm25 - min_bm25

    raw_cos: list[float] = []
    for cid, _ in lexical_hits:
        idx = id_to_idx.get(cid)
        if idx is not None:
            cos_sim = float(
                np.dot(vector_index.embeddings[idx], q_vec[0])
            )
            raw_cos.append(max(0.0, cos_sim))
        else:
            raw_cos.append(0.0)

    max_cos = max(raw_cos)
    min_cos = min(raw_cos)
    cos_span = max_cos - min_cos

    reranked: list[tuple[str, float]] = []
    for (cid, bm25_score), cos_val in zip(lexical_hits, raw_cos):
        norm_bm25 = (
            (bm25_score - min_bm25) / span if span > 0.0 else 1.0
        )
        norm_cos = (
            (cos_val - min_cos) / cos_span if cos_span > 0.0 else 0.0
        )
        blended = (
            lexical_weight * norm_bm25 + semantic_weight * norm_cos
        )
        reranked.append((cid, blended))

    reranked.sort(key=lambda item: item[1], reverse=True)
    return reranked[:k]

    # selected: list[tuple[str, float]] = []
    # file_counts: dict[str, int] = {}
    # pool_top = reranked[: max(k * 3, 15)]
    # for cid, score in pool_top:
    #     meta = bm25_index.chunk_metadata.get(cid, {})
    #     f_path = str(meta.get("file_path", ""))
    #     seen = file_counts.get(f_path, 0)
    #     adjusted = score * (0.93 ** seen)
    #     file_counts[f_path] = seen + 1
    #     selected.append((cid, adjusted))

    # selected.sort(key=lambda item: item[1], reverse=True)
    # return selected[:k]


# def search_hybrid(
#     query: str,
#     bm25_index: BM25Index,
#     vector_index: VectorIndex,
#     embedder: SemanticEmbedder,
#     k: int = 5,
#     rrf_k: int = 60,
#     lexical_weight: float = 0.85,
#     semantic_weight: float = 0.15,
#     k1: float = 1.5,
#     b: float = 0.75,
# ) -> list[tuple[str, float]]:
#     """
#     Run lexical BM25 and semantic vector search, then fuse with RRF.

#     Fetches a deeper candidate pool from each retriever before fusion
#     so relevant chunks ranked just outside top-k can still surface.
#     """
#     if k <= 0 or not query.strip():
#         return []

#     pool_k = max(k * 3, 20)
#     lexical_hits = search_bm25(
#         query, bm25_index, top_k=pool_k, k1=k1, b=b
#     )
#     semantic_hits = vector_index.search(query, embedder, k=pool_k)

#     return reciprocal_rank_fusion(
#         lexical_results=lexical_hits,
#         semantic_results=semantic_hits,
#         k=k,
#         rrf_k=rrf_k,
#         lexical_weight=lexical_weight,
#         semantic_weight=semantic_weight,
#     )


def main() -> None:
    """Standalone smoke test for Reciprocal Rank Fusion."""
    lex = [("doc_a_0_100", 12.4), ("doc_b_0_100", 9.1), ("doc_c_0_100", 4.0)]
    sem = [("doc_b_0_100", 0.89), ("doc_d_0_100", 0.84), ("doc_a_0_100", 0.72)]
    fused = reciprocal_rank_fusion(lex, sem, k=3)
    for cid, score in fused:
        print(f"{cid}: {score:.6f}")


if __name__ == "__main__":
    main()
