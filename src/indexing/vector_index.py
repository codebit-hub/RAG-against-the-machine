"""
Lightweight CPU semantic vector index using all-MiniLM-L6-v2.
Stores L2-normalized float32 embeddings (.npy) alongside chunk IDs (.json).
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


class VectorIndexError(Exception):
    """Raised when vector index files are missing or corrupted."""


class SemanticEmbedder:
    """CPU-friendly text embedder using mean pooling + L2 normalization."""

    def __init__(
        self,
        model_name: str,
        cache_dir: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = torch.device("cpu")
        self.tokenizer: Any = AutoTokenizer.from_pretrained(
            model_name, cache_dir=cache_dir
        )
        self.model: Any = AutoModel.from_pretrained(
            model_name, cache_dir=cache_dir
        )
        self.model.to(self.device)
        self.model.eval()

    def encode(
        self,
        texts: list[str],
        batch_size: int = 32,
        show_progress: bool = False,
    ) -> NDArray[np.float32]:
        """Encode a list of texts into L2-normalized float32 vectors."""

        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        # Create a list to store the embedding array produced by each batch.
        batches: list[NDArray[np.float32]] = []

        # Generate batch start indices (batch_size=32): 0, 32, 64, 96
        starts = range(0, len(texts), batch_size)

        # Wrap the batch indices in a progress bar
        iterator = tqdm(
            starts,
            desc="Embedding",
            unit="batch",
            disable=not show_progress,
        )

        # Disable gradient calculation to reduce memory usage
        # and inference; embeddings do not need to support training.
        with torch.no_grad():
            for idx in iterator:
                batch_texts = texts[idx: idx + batch_size]
                # pads texts in the batch to the same length.
                # cuts texts longer than 256 tokens.
                # returns PyTorch tensors.
                # returns input IDs with attention masks
                encoded = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                )

                # Move tokanized output tensor to CPU device
                encoded = {k: v.to(self.device) for k, v in encoded.items()}

                # Run MiniLM model, pass encoded values
                outputs = self.model(**encoded)

                # Convert token-level embeddings into
                # one sentence-level vector per text
                # using attention-masked mean pooling.
                # Padding tokens do not contribute to the result.
                pooled = self._mean_pool(
                    outputs.last_hidden_state, encoded["attention_mask"]
                )

                # Normalizes each embedding to unit length
                # across its feature dimension.
                normalized = torch.nn.functional.normalize(
                    pooled, p=2, dim=1
                )

                # Makes dot product between two vectors
                # equivalent to cosine similarity.
                batches.append(
                    normalized.cpu().numpy().astype(np.float32)
                )

        # returns and stacks all batch arrays vertically into one 2D array
        return np.vstack(batches)

    @staticmethod
    def _mean_pool(
        token_embeddings: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute attention-masked mean pooling over token embeddings."""

        # Converts mask from [batch_size, tokens]
        # to [batch_size, tokens, embedding_dim].
        # Each token embedding dimension receives a mask value of 1
        # for real tokens and 0 for padding.
        mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size())

        # Converts mask values from integers to floating-point numbers
        # for multiplication.
        mask_float = mask.float()

        # Sets padding embeddings to zero, then sums the remaining
        # token embeddings across the token dimension.
        summed = torch.sum(token_embeddings * mask_float, dim=1)

        # Counts non-padding tokens for each text.
        counts = torch.clamp(mask_float.sum(dim=1), min=1e-9)

        # Divides each text’s embedding sum by
        # its number of real tokens.
        # Produces one mean-pooled embedding per text
        # with shape [batch_size, embedding_dim].
        return summed / counts


class VectorIndex:
    """Dense vector index aligned by chunk_id with BM25Index."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.chunk_ids: list[str] = []
        self.embeddings: NDArray[np.float32] = np.empty(
            (0, 0), dtype=np.float32
        )

    def add_chunks(
        self,
        chunk_ids: list[str],
        texts: list[str],
        embedder: SemanticEmbedder,
        batch_size: int = 32,
        show_progress: bool = True,
    ) -> None:
        """Encode and append new chunks to the vector index."""

        if not chunk_ids or not texts:
            return

        # Convert texts into normalized embedding vectors
        new_vecs = embedder.encode(
            texts, batch_size=batch_size, show_progress=show_progress
        )

        # If the index is empty, assigns those vectors directly.
        # Else stacks new vectors below the existing embeddings.
        if self.embeddings.size == 0:
            self.embeddings = new_vecs
        else:
            self.embeddings = np.vstack([self.embeddings, new_vecs])

        # Appends the chunk IDs, preserving row-to-ID alignment.
        # chunk_ids and texts must have the same length.
        self.chunk_ids.extend(chunk_ids)

    def remove_file(self, file_path: str) -> int:
        """Remove all vectors whose chunk_id belongs to file_path."""

        # Builds a prefix like file_path_ and
        # keeps chunk IDs that do not match it.
        prefix = f"{file_path}_"

        # Filters the embeddings by the same retained indices.
        keep_indices = [
            i for i, cid in enumerate(self.chunk_ids)
            if not cid.startswith(prefix)
        ]

        # Returns the number of removed chunks.
        removed = len(self.chunk_ids) - len(keep_indices)
        if removed == 0:
            return 0

        # Resets embeddings to an empty array when all chunks are removed.
        self.chunk_ids = [self.chunk_ids[i] for i in keep_indices]
        if keep_indices and self.embeddings.size > 0:
            self.embeddings = self.embeddings[keep_indices]
        else:
            self.embeddings = np.empty((0, 0), dtype=np.float32)
        return removed

    def search(
        self,
        query: str,
        embedder: SemanticEmbedder,
        k: int = 5,
    ) -> list[tuple[str, float]]:
        """Return top-k (chunk_id, cosine_similarity) pairs."""

        if not self.chunk_ids or self.embeddings.size == 0 or k <= 0:
            return []

        # Encodes the query into the same normalized embedding space
        # used for document chunks.
        q_vec = embedder.encode([query], batch_size=1, show_progress=False)

        # Calculates cosine similarity using matrix multiplication.
        # Since embeddings are L2-normalized, their dot product
        # represents cosine similarity.
        # @ - matrix multiplication operator.
        scores = self.embeddings @ q_vec[0]

        # Prevents requesting more results than the index contains.
        top_k = min(k, len(self.chunk_ids))

        # Sorts chunk indices by similarity from highest to lowest
        # and keeps only the top k.
        top_indices = np.argsort(scores)[::-1][:top_k]

        # Maps matching embedding rows back to their chunk IDs
        # and returns (chunk_id, similarity_score) pairs.
        return [
            (self.chunk_ids[int(i)], float(scores[int(i)]))
            for i in top_indices
        ]

    def save(self, index_dir: Path) -> None:
        """Save embeddings (.npy) and metadata (.json) to index_dir."""

        # Checks index_dir
        index_dir.mkdir(parents=True, exist_ok=True)

        # Saves normalized embedding rows
        vec_path = index_dir / "vector_embeddings.npy"
        meta_path = index_dir / "vector_metadata.json"

        np.save(vec_path, self.embeddings)

        # Automically saves metadata to .json
        meta = {
            "model_name": self.model_name,
            "chunk_ids": self.chunk_ids,
        }

        tmp_meta = meta_path.with_suffix(".tmp")
        with open(tmp_meta, "w", encoding="utf-8") as handle:
            json.dump(meta, handle, indent=2)
        tmp_meta.replace(meta_path)

    @classmethod
    def load(cls, index_dir: Path) -> "VectorIndex":
        """Load embeddings and metadata from index_dir."""

        vec_path = index_dir / "vector_embeddings.npy"
        meta_path = index_dir / "vector_metadata.json"

        if not vec_path.exists() or not meta_path.exists():
            raise VectorIndexError(
                f"Vector index not found in '{index_dir}'."
            )

        try:
            with open(meta_path, "r", encoding="utf-8") as handle:
                meta = json.load(handle)
            embeddings = np.load(vec_path).astype(np.float32)
        except (OSError, ValueError, json.JSONDecodeError) as err:
            raise VectorIndexError(
                f"Corrupted vector index in '{index_dir}': {err}"
            ) from None

        chunk_ids = meta.get("chunk_ids")

        if not isinstance(chunk_ids, list):
            raise VectorIndexError("Invalid chunk_ids in vector metadata.")

        if embeddings.size > 0 and len(chunk_ids) != embeddings.shape[0]:
            raise VectorIndexError(
                "Mismatch between vector rows and chunk_ids."
            )

        v_index = cls(model_name=str(meta.get("model_name", "")))
        v_index.chunk_ids = [str(c) for c in chunk_ids]
        v_index.embeddings = embeddings
        return v_index


def main() -> None:
    """Standalone smoke test for SemanticEmbedder and VectorIndex."""

    from src.config import ConfigManager

    model_name = str(ConfigManager().get("embed_model_name"))
    embedder = SemanticEmbedder(model_name=model_name)
    v_index = VectorIndex(model_name=model_name)

    sample_ids = ["doc_a_0_40", "doc_b_0_40"]
    sample_texts = [
        "Press Ctrl+P to open the print dialog and print the page.",
        "Cycling and jogging are great outdoor weekend hobbies.",
    ]

    v_index.add_chunks(sample_ids, sample_texts, embedder, show_progress=False)

    results = v_index.search("how do I print a document?", embedder, k=2)
    for cid, score in results:
        print(f"{cid}: {score:.4f}")


if __name__ == "__main__":
    main()
