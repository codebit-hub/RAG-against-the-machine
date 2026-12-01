"""
Diagnostic script to inspect missed Recall@5 questions on a dataset.
Compares student search results against ground-truth AnsweredQuestions.
"""

import json
import sys
from pathlib import Path
from typing import Any


def _extract_entries(data: Any) -> list[dict[str, Any]]:
    """Extract question entries from either Answered or Student JSON."""

    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        for key in ("rag_questions", "search_results", "questions"):
            val = data.get(key)
            if isinstance(val, list):
                return val
    return []


def _spans_overlap(
    pred: dict[str, Any], truth: dict[str, Any]
) -> bool:
    """Return True if two source spans refer to the same file and overlap."""

    p_path = str(pred.get("file_path", "")).replace("\\", "/")
    t_path = str(truth.get("file_path", "")).replace("\\", "/")
    if not p_path.endswith(t_path) and not t_path.endswith(p_path):
        return False

    p_start = int(pred.get("first_character_index", 0))
    p_end = int(pred.get("last_character_index", 0))
    t_start = int(truth.get("first_character_index", 0))
    t_end = int(truth.get("last_character_index", 0))

    return max(p_start, t_start) < min(p_end, t_end)


def analyze(pred_path: Path, truth_path: Path, k: int = 5) -> None:
    """Print missed questions with ground-truth vs top-k predicted files."""

    pred_data = json.loads(pred_path.read_text(encoding="utf-8"))
    truth_data = json.loads(truth_path.read_text(encoding="utf-8"))

    preds = _extract_entries(pred_data)
    truths = _extract_entries(truth_data)

    misses = 0
    for idx, (p_item, t_item) in enumerate(zip(preds, truths), start=1):
        p_sources = (
            p_item.get("retrieved_sources")
            or p_item.get("sources")
            or []
        )[:k]
        t_sources = t_item.get("sources", [])

        hit = any(
            _spans_overlap(ps, ts)
            for ps in p_sources
            for ts in t_sources
        )
        if not hit:
            misses += 1
            q_text = str(t_item.get("question", "")).strip()
            t_files = [
                f"{s.get('file_path')} "
                f"({s.get('first_character_index')}-"
                f"{s.get('last_character_index')})"
                for s in t_sources
            ]
            p_files = [
                f"{s.get('file_path')} "
                f"({s.get('first_character_index')}-"
                f"{s.get('last_character_index')})"
                for s in p_sources
            ]
            print(f"\n[Miss #{misses} | Q{idx}] {q_text}")
            print(f"  TRUTH : {t_files}")
            for rank, pf in enumerate(p_files, start=1):
                print(f"  TOP {rank} : {pf}")

    print(f"\nTotal misses at Recall@{k}: {misses} / {len(truths)}")


def main() -> None:
    """Run error analysis from CLI arguments."""

    pred = Path(
        sys.argv[1]
        if len(sys.argv) > 1
        else "data/output/search_results/UnansweredQuestions/"
        "dataset_docs_public.json"
    )
    truth = Path(
        sys.argv[2]
        if len(sys.argv) > 2
        else "data/datasets/AnsweredQuestions/dataset_docs_public.json"
    )
    analyze(pred, truth, k=5)


if __name__ == "__main__":
    main()
