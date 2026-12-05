"""
Hybrid retrieval combining BM25 lexical search and dense vector search
via rerank-first hybrid retrieval.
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
    method: str = "blend",
) -> list[tuple[str, float]]:
    """
    Hybrid retrieval combining BM25 lexical and dense vector search.
    Supports 'blend' (rerank-first score normalization) and 'rrf'
    (Reciprocal Rank Fusion over independent lexical and semantic rankings).
    """

    # Returns no results for negative top_k results or empty query.
    if k <= 0 or not query.strip():
        return []

    # Retrieves pool_k or at least 50 BM25 candidates for reranking;
    # only the number of candidates examined before reranking
    pool_k = max(k * 5, 50)

    # Executes BM25 search with configurable k1 and b;
    # returns candidates in descending BM25 score order
    lexical_hits = search_bm25(
        query, bm25_index, top_k=pool_k, k1=k1, b=b
    )

    # Falls back to plain BM25 if vectors are unavailable.
    if vector_index.embeddings.size == 0 or not vector_index.chunk_ids:
        return lexical_hits[:k]

    if method == "rrf":
        semantic_hits = vector_index.search(query, embedder, k=pool_k)
        return reciprocal_rank_fusion(
            lexical_hits,
            semantic_hits,
            k=k,
            rrf_k=rrf_k,
            lexical_weight=lexical_weight,
            semantic_weight=semantic_weight,
        )

    if not lexical_hits:
        return []

    # Converts the query into an embedding with
    # fall back to BM25 if encoding fails.
    q_vec = embedder.encode([query], batch_size=1, show_progress=False)
    if q_vec.size == 0:
        return lexical_hits[:k]

    # Maps chunk IDs to positions in the embedding matrix.
    # By querying this dict by chunk_id, we get idx that is queried to v_index
    # in the same span. lexical idx is used for indexing vector embeddings.
    id_to_idx: dict[str, int] = {
        cid: idx for idx, cid in enumerate(vector_index.chunk_ids)
    }

    # Establish normalization ranges for BM25 and cosine scores.
    # Measures the BM25 score range used for normalization.
    max_bm25 = max(score for _, score in lexical_hits)
    min_bm25 = min(score for _, score in lexical_hits)
    span = max_bm25 - min_bm25

    # Creates a list to store cosine similarity for
    # each BM25 candidate, in the same order.
    raw_cos: list[float] = []
    for cid, _ in lexical_hits:
        # Finds the candidate’s row in vector_index.embeddings.
        idx = id_to_idx.get(cid)
        # Processes only candidates that have an embedding.
        if idx is not None:
            # Computes the dot product between the candidate embedding and
            # query embedding. The vectors normalized = cosine similarity.
            cos_sim = float(
                np.dot(vector_index.embeddings[idx], q_vec[0])
            )
            # Records the similarity, clamping negative values to 0.
            raw_cos.append(max(0.0, cos_sim))
        else:
            # Assigns zero similarity when the candidate has no embedding.
            raw_cos.append(0.0)

    # Finds highest/lowest cosine similarity among candidates for span.
    max_cos = max(raw_cos)
    min_cos = min(raw_cos)
    cos_span = max_cos - min_cos

    # Creates the final (chunk_id, blended_score) list
    reranked: list[tuple[str, float]] = []

    # Iterates over BM25 hits and corresponding cosine scores in parallel.
    for (cid, bm25_score), cos_val in zip(lexical_hits, raw_cos):
        # Rescales BM25 to [0, 1]; if every candidate has the same BM25 score,
        # it assigns all candidates 1.0.
        norm_bm25 = (
            (bm25_score - min_bm25) / span if span > 0.0 else 1.0
        )

        # Rescales cosine similarity to [0, 1];
        # if all cosine values are equal, it assigns 0.0. No distinguishing.
        norm_cos = (
            (cos_val - min_cos) / cos_span if cos_span > 0.0 else 0.0
        )

        # Computes the weighted hybrid score.
        blended = (
            lexical_weight * norm_bm25 + semantic_weight * norm_cos
        )

        # Adds the candidate and its blended score to the result.
        reranked.append((cid, blended))

    # Sorts candidates from highest to lowest blended score.
    reranked.sort(key=lambda item: item[1], reverse=True)

    return reranked[:k]


def main() -> None:
    """Standalone smoke test for Reciprocal Rank Fusion."""
    lex = [("doc_a_0_100", 12.4), ("doc_b_0_100", 9.1), ("doc_c_0_100", 4.0)]
    sem = [("doc_b_0_100", 0.89), ("doc_d_0_100", 0.84), ("doc_a_0_100", 0.72)]
    fused = reciprocal_rank_fusion(lex, sem, k=3)
    for cid, score in fused:
        print(f"{cid}: {score:.6f}")


if __name__ == "__main__":
    main()
