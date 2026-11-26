"""
Cross-encoder reranker for second-stage retrieval refinement.
Scores (query, chunk) pairs jointly using a lightweight MiniLM model.
"""

from pathlib import Path

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from src.indexing.idf import BM25Index


class CrossEncoderReranker:
    """Reranks top retrieval candidates with a cross-encoder model."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ) -> None:
        self.model_name = model_name
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            model_name
        )
        self._model.eval()

    @staticmethod
    def _read_chunk(
        chunk_id: str,
        bm25_index: BM25Index,
        corpus_path: Path | None,
    ) -> str:
        """Read the raw text span for chunk_id from disk."""
        meta = bm25_index.chunk_metadata.get(chunk_id, {})
        raw_path = str(meta.get("file_path", ""))
        if not raw_path or "\x00" in raw_path:
            return f"File: {raw_path}"
        start = int(meta.get("first_character_index", 0))
        end = int(meta.get("last_character_index", 0))

        target = Path(raw_path)
        if not target.exists() and corpus_path is not None:
            target = corpus_path / raw_path

        try:
            if not target.is_file():
                return f"File: {raw_path}"
            text = target.read_text(encoding="utf-8", errors="replace")
            return f"File: {raw_path}\n{text[start:end]}"
        except OSError:
            return f"File: {raw_path}"

    def rerank(
        self,
        query: str,
        candidates: list[tuple[str, float]],
        bm25_index: BM25Index,
        top_k: int = 5,
        corpus_path: Path | None = None,
    ) -> list[tuple[str, float]]:
        """Score candidates with the cross-encoder and return top_k."""
        if not candidates or top_k <= 0:
            return []

        texts = [
            self._read_chunk(cid, bm25_index, corpus_path)
            for cid, _ in candidates
        ]
        queries = [query] * len(texts)

        encoded = self._tokenizer(
            queries,
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )

        with torch.no_grad():
            logits = self._model(**encoded).logits.squeeze(-1)

        scores = (
            [float(logits.item())]
            if logits.ndim == 0
            else [float(val) for val in logits.tolist()]
        )

        paired = [
            (cid, score)
            for (cid, _), score in zip(candidates, scores)
        ]
        paired.sort(key=lambda item: item[1], reverse=True)
        return paired[:top_k]
