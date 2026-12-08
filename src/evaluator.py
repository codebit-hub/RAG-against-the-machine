"""
Evaluation module for computing retrieval recall@k against ground-truth
AnsweredQuestions datasets using character-span IoU matching.
"""

from pathlib import Path
from typing import Callable

from pydantic import ValidationError
from tqdm import tqdm

from src.dataset_runner import _read_json
from src.models import (
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)


def compute_span_iou(src_a: MinimalSource, src_b: MinimalSource) -> float:
    """Compute character-span Intersection over Union for two sources."""

    # Path validation
    if src_a.file_path != src_b.file_path:
        return 0.0

    # Compute overlap
    start = max(src_a.first_character_index, src_b.first_character_index)
    end = min(src_a.last_character_index, src_b.last_character_index)
    inter = max(0, end - start)

    # Return 0, if no overlap
    if inter == 0:
        return 0.0

    # Calculate non-negative span lengths
    # Preventing reversed/invalid spans from producing negative lengths.
    len_a = max(0, src_a.last_character_index - src_a.first_character_index)
    len_b = max(0, src_b.last_character_index - src_b.first_character_index)

    # Calculate IoU
    union = len_a + len_b - inter

    if union <= 0:
        return 0.0

    # Return IoU value
    return inter / union


def _resolve_cutoffs(max_k: int, requested_k: int | None) -> list[int]:
    """Build sorted recall@k cutoffs bounded by requested_k or max_k."""

    # evaluation always uses familiar cutoffs where applicable
    # while respecting the effective result limit and any custom cutoff.

    # Standard evaluation cutoffs
    standard = (1, 3, 5, 10)

    # Use requested k or othwerise max_k
    limit = requested_k if requested_k is not None else max_k

    # Protect against invalid or missing nonpositive limits
    if limit <= 0:
        return list(standard)

    # first includes every standard cutoff not exceeding the limit.
    # If the limit itself is not already included,
    # adds the limit and sorts the result.
    cutoffs = [c for c in standard if c <= limit]
    if limit not in cutoffs:
        cutoffs.append(limit)
        cutoffs.sort()

    return cutoffs


def _question_recall_at_k(
    gt_sources: list[MinimalSource],
    pred_sources: list[MinimalSource],
    k: int,
    iou_threshold: float,
) -> float:
    """Compute recall@k for a single question's ground-truth sources."""

    # Recall value treats every ground-truth source as equally important
    # and can range from 0.0 to 1.0.

    # Return 0 if query retrieved no ground-truth sources or k <= 0
    if not gt_sources or k <= 0:
        return 0.0

    # Keep only first k predicted sources
    top_preds = pred_sources[:k]

    # Count one hit for each ground-truth source
    # that matches at least one top prediction.
    hits = 0
    for gt in gt_sources:
        # A match occurs when compute_span_iou(gt, pred) >= iou_threshold.
        if any(
            compute_span_iou(gt, pred) >= iou_threshold
            for pred in top_preds
        ):
            hits += 1

    # divide and return the number of matched ground-truth sources by
    # the total number of ground-truth sources
    return hits / len(gt_sources)


def evaluate_search_results(
    results_path: Path,
    dataset_path: Path,
    err_cls: type[Exception],
    warn_fn: Callable[[str], None],
    k: int | None = None,
    iou_threshold: float = 0.05,
) -> dict[int, float]:
    """Compute recall@k for StudentSearchResults against ground truth."""

    # Validate inputs, load ground-truth and search results,
    # calculate average recall@k across set of questions.
    # Return a dictionary such as {1: 0.6, 3: 0.8, 5: 1.0}.

    # Validate permissible iou_threshold values 0 <-> 1
    if iou_threshold < 0.0 or iou_threshold > 1.0:
        raise err_cls(
            f"'iou_threshold' must be in [0.0, 1.0] (got {iou_threshold})."
        )

    # Validate k, which can't be negative
    if k is not None and k <= 0:
        raise err_cls(f"'k' must be > 0 (got {k}).")

    # Read results from external JSON file
    raw_res = _read_json(results_path, "Search results", err_cls)
    try:
        student_results = StudentSearchResults.model_validate(raw_res)

    except ValidationError as err:
        raise err_cls(
            f"Invalid StudentSearchResults format: {err}"
        ) from None

    # Read ground-truth dataset sources from external JSON
    raw_ds = _read_json(dataset_path, "Dataset", err_cls)
    try:
        dataset = RagDataset.model_validate(raw_ds)

    except ValidationError as err:
        raise err_cls(f"Invalid dataset format: {err}") from None

    # Keep only questions that contain answered ground-truth sources.
    gt_questions = [
        q for q in dataset.rag_questions if isinstance(q, AnsweredQuestion)
    ]
    if not gt_questions:
        raise err_cls(
            "Dataset contains no ground-truth 'sources' to evaluate against."
        )

    # Map every predicted question ID to its retrieved source list
    # "q1": [predicted_source_1, predicted_source_2],
    pred_by_id: dict[str, list[MinimalSource]] = {
        item.question_id: item.retrieved_sources
        for item in student_results.search_results
    }

    # Count ground-truth questions with no corresponding search-result entry.
    # Missing questions receive 0.0 recall for each cutoff.
    missing_count = sum(
        1 for q in gt_questions if q.question_id not in pred_by_id
    )
    if missing_count > 0:
        warn_fn(
            f"{missing_count} of {len(gt_questions)} ground-truth "
            "questions were not found in search results."
        )

    # Create recall cutoffs, initialize their totals, and
    # track how many questions are evaluated.
    cutoffs = _resolve_cutoffs(student_results.k, k)
    totals: dict[int, float] = {c: 0.0 for c in cutoffs}
    evaluated_count = 0
    empty_gt_count = 0

    for question in tqdm(gt_questions, desc="Evaluating Recall@k"):

        # Skip answered questions whose ground-truth source list is empty.
        if not question.sources:
            empty_gt_count += 1
            continue

        # Gets the question’s predicted sources or an empty list,
        # then marks the question as evaluable.
        preds = pred_by_id.get(question.question_id, [])
        evaluated_count += 1

        # Calculates recall at each cutoff.
        for cutoff in cutoffs:
            totals[cutoff] += _question_recall_at_k(
                question.sources, preds, cutoff, iou_threshold
            )

    if empty_gt_count > 0:
        warn_fn(
            f"Skipped {empty_gt_count} questions with empty ground-truth "
            "sources."
        )

    if evaluated_count == 0:
        raise err_cls(
            "No evaluable questions with non-empty ground-truth sources."
        )
    # matching 2 out of 4 ground-truth sources gives Recall@4 = 0.5
    return {c: totals[c] / evaluated_count for c in cutoffs}
