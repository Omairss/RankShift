"""Probability-Pearson RankShift over NumPy category counts.

Fix the category mapping before evaluation, with a bucket for unseen values.
Use reference_q on reference rows, pearson_score on disjoint calibration and
test rows, then split_conformal_pvalues to compare test scores. A test window
alerts when its p-value is at most the chosen alert limit.

The DuckDB query in sql/rankshift.sql reads one event per row from
events(role, w, cat), with roles 'ref', 'cal', and 'test'. Supply the number
of categories in the fixed mapping, tau, score_key_decimals, top_k, and alpha
as named query parameters.
"""
from __future__ import annotations

import numpy as np


TAU = 1.0
SCORE_KEY_DECIMALS = 6


def reference_q(
    ref_counts: np.ndarray, C: int | None = None, tau: float = TAU,
) -> np.ndarray:
    """Return smoothed reference shares. When set, C must match the count width."""
    counts = np.asarray(ref_counts, dtype=np.float64)
    if counts.ndim > 1:
        counts = counts.sum(axis=0)
    category_count = counts.shape[0]
    if C is not None and C != category_count:
        raise ValueError("C must match the category dimension")
    return (counts + tau / category_count) / (counts.sum() + tau)


def pearson_cells(counts: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Return each category's contribution; empty windows contribute zero."""
    counts = np.asarray(counts, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if counts.shape[-1] != q.shape[0]:
        raise ValueError("counts and q must have the same category dimension")
    if np.any(q <= 0.0):
        raise ValueError("q must be strictly positive")

    totals = counts.sum(axis=-1, keepdims=True)
    p = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0.0)
    result = (p - q) ** 2 / q
    return np.where(totals > 0.0, result, 0.0)


def pearson_score(counts: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Return the sum of the category contributions in each window."""
    return pearson_cells(counts, q).sum(axis=-1)


def score_key(scores: np.ndarray, decimals: int = SCORE_KEY_DECIMALS) -> np.ndarray:
    """Round nonnegative scores to a fixed key with half ties upward."""
    values = np.asarray(scores, dtype=np.float64)
    scale = 10.0**decimals
    return np.floor(values * scale + 0.5) / scale


def split_conformal_pvalues(
    test_scores: np.ndarray,
    calibration_scores: np.ndarray,
    decimals: int = SCORE_KEY_DECIMALS,
) -> np.ndarray:
    """Compare score keys computed against the same fixed reference."""
    calibration_keys = np.sort(score_key(calibration_scores, decimals))
    test_keys = score_key(test_scores, decimals)
    greater_or_equal = calibration_keys.size - np.searchsorted(
        calibration_keys, test_keys, side="left"
    )
    return (1.0 + greater_or_equal) / (calibration_keys.size + 1.0)


def direction(counts: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Return -1, 0, or 1 according to the current-reference share change."""
    counts = np.asarray(counts, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if counts.shape[-1] != q.shape[0]:
        raise ValueError("counts and q must have the same category dimension")
    totals = counts.sum(axis=-1, keepdims=True)
    p = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0.0)
    result = np.sign(p - q).astype(np.int8)
    return np.where(totals > 0.0, result, 0).astype(np.int8)


def topk_increasing_drivers(
    counts: np.ndarray, q: np.ndarray, k: int,
) -> list[list[tuple[int, float]]]:
    """Rank increasing categories by contribution, then category index."""
    if k < 0:
        raise ValueError("k must be nonnegative")
    values = np.atleast_2d(pearson_cells(counts, q))
    signs = np.atleast_2d(direction(counts, q))
    output = []
    for row, row_signs in zip(values, signs, strict=True):
        candidates = np.where((row_signs > 0) & (row > 0.0))[0]
        ordered = sorted(candidates.tolist(), key=lambda category: (-float(row[category]), category))
        output.append([(int(category), float(row[category])) for category in ordered[:k]])
    return output
