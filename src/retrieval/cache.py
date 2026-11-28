"""
Index and query result caching to speed up cold starts and repeated queries.
Uses fingerprint-validated binary index caching and bounded JSON query caching.
"""

import hashlib
import json
import pickle
from pathlib import Path
from typing import Any

from src.indexing.idf import BM25Index


class IndexCache:
    """
    Two-tier cache (in-memory + disk pickle) for BM25Index.
    Automatically invalidates when bm25_index.json changes on disk.
    """

    def __init__(self) -> None:
        self._mem_index: BM25Index | None = None
        self._mem_sig: str = ""

    @staticmethod
    def file_signature(index_json_path: Path) -> str:
        """Return a stable fingerprint based on file mtime_ns and size."""

        # Generates path-related stats: file _size, _st_mtime_ns
        stat = index_json_path.stat()
        return f"{stat.st_mtime_ns}:{stat.st_size}"

    def load_bm25(self, index_dir: Path) -> BM25Index:
        """
        Load BM25Index using in-memory cache, then binary disk cache,
        falling back to JSON parsing and refreshing the cache.
        """

        # Check index file presence
        json_path = index_dir / "bm25_index.json"
        if not json_path.exists():
            raise FileNotFoundError(f"Index not found at '{json_path}'.")

        # Creates signature: file's st_mtime_ns: size
        sig = self.file_signature(json_path)

        # Tier 1: In-memory cache check (instant for repeated http calls)
        if self._mem_index is not None and self._mem_sig == sig:
            return self._mem_index

        # Tier 2: Binary pickle cache on disk (fast cold start)
        pkl_path = index_dir / "bm25_index.pkl"
        sig_path = index_dir / "bm25_index.sig"

        # Only attempts disk-cache loading if both cache files exist.
        if pkl_path.exists() and sig_path.exists():
            try:
                saved_sig = sig_path.read_text(encoding="utf-8").strip()
                # Only uses the pickle if it matches the current JSON sig.
                if saved_sig == sig:
                    with open(pkl_path, "rb") as handle:
                        cached = pickle.load(handle)
                    if isinstance(cached, BM25Index):
                        self._mem_index = cached
                        self._mem_sig = sig
                        return cached
            except (OSError, pickle.PickleError, EOFError, ValueError):
                pass

        # Fallback: Parse JSON and populate both cache tiers

        # Loads a fresh BM25Index directly from JSON.
        bm25_index = BM25Index.load(json_path)

        # Stores newly loaded index in on-disk pickle and signature files.
        self._save_disk_cache(pkl_path, sig_path, bm25_index, sig)

        # Stores the newly loaded index and sig in memory.
        self._mem_index = bm25_index
        self._mem_sig = sig

        return bm25_index

    @staticmethod
    def _save_disk_cache(
        pkl_path: Path,
        sig_path: Path,
        bm25_index: BM25Index,
        sig: str,
    ) -> None:
        """Write binary cache and signature atomically; ignore I/O errors."""

        try:
            # Replaces .pkl with .pkl.tmp
            tmp_pkl = pkl_path.with_suffix(".pkl.tmp")

            with open(tmp_pkl, "wb") as handle:
                # Uses the newest/highest-compatible serialization protocol.
                pickle.dump(
                    bm25_index, handle, protocol=pickle.HIGHEST_PROTOCOL
                )
            tmp_pkl.replace(pkl_path)

            sig_path.write_text(sig, encoding="utf-8")

        except (OSError, pickle.PickleError):
            pass


class QueryCache:
    """
    Persistent bounded cache for search results keyed by query parameters
    and the active index signature in query_cache.json.
    """

    def __init__(self, cache_file: Path, max_entries: int = 512) -> None:
        self.cache_file = cache_file
        self.max_entries = max(1, max_entries)
        self._data: dict[str, list[list[Any]]] = self._load()

    def _load(self) -> dict[str, list[list[Any]]]:
        """Load cached entries from disk, returning empty dict on error."""

        if not self.cache_file.exists():
            return {}

        try:
            raw = json.loads(self.cache_file.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw

        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            pass

        return {}

    def _save(self) -> None:
        """Persist cache atomically to disk; ignore non-fatal I/O errors."""

        try:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)

            tmp_path = self.cache_file.with_suffix(".tmp")
            tmp_path.write_text(
                json.dumps(self._data), encoding="utf-8"
            )
            tmp_path.replace(self.cache_file)

        except OSError:
            pass

    @staticmethod
    def make_key(
        query: str,
        top_k: int,
        hybrid: bool,
        expand: bool,
        k1: float,
        b: float,
        index_sig: str,
    ) -> str:
        """Build a deterministic SHA-256 cache key."""

        payload = (
            f"{query}|{top_k}|{hybrid}|{expand}|"
            f"{k1:.4f}|{b:.4f}|{index_sig}"
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> list[tuple[str, float]] | None:
        """Return cached (chunk_id, score) list from query_cache.json."""


        # Looks up the key in memory (chunk_id, score)
        entry = self._data.get(key)
        if not isinstance(entry, list):
            return None

        # Begins conversion and validation of the stored pairs.
        try:
            return [(str(pair[0]), float(pair[1])) for pair in entry]

        except (IndexError, TypeError, ValueError):
            return None

    def set(self, key: str, results: list[tuple[str, float]]) -> None:
        """Stores search results under key in from query_cache.json."""

        # Gets the dictionary’s first key, representing the oldest insertion.
        # Removes the oldest entry to make room.
        if len(self._data) >= self.max_entries and key not in self._data:
            oldest_key = next(iter(self._data))
            del self._data[oldest_key]

        # Converts tuples into lists because JSON has no tuple type.
        # Writes the updated cache to disk.
        self._data[key] = [[cid, score] for cid, score in results]
        self._save()


def main() -> None:
    """Standalone smoke test for QueryCache."""

    tmp_file = Path("data/processed/.smoke_query_cache.json")

    q_cache = QueryCache(tmp_file, max_entries=10)

    key = q_cache.make_key("test", 5, False, False, 1.5, 0.75, "sig1")

    q_cache.set(key, [("doc_a_0_100", 12.34)])

    print(f"Cache hit: {q_cache.get(key)}")

    if tmp_file.exists():
        tmp_file.unlink()


if __name__ == "__main__":
    main()
