from pathlib import Path

import duckdb
import numpy as np
import pytest

from rankshift import (
    pearson_score,
    reference_q,
    score_key,
    split_conformal_pvalues,
    topk_increasing_drivers,
)


def test_reference_pools_counts_and_normalizes_unseen_category() -> None:
    counts = np.array([[3, 0, 0], [2, 1, 0]])

    np.testing.assert_allclose(reference_q(counts, C=3, tau=3.0), [6 / 9, 2 / 9, 1 / 9])


@pytest.mark.parametrize("category_count", [2, 4])
def test_reference_rejects_mismatched_category_count(category_count: int) -> None:
    counts = np.array([[3, 0, 0], [2, 1, 0]])

    with pytest.raises(ValueError, match="C must match the category dimension"):
        reference_q(counts, C=category_count)


def test_rounded_score_ties_count_toward_conformal_pvalues() -> None:
    calibration = np.array([0.00781249, 0.0078125, 0.02])
    scores = np.array([0.00781251, 0.02, 0.020001])

    np.testing.assert_array_equal(score_key(calibration), [0.007812, 0.007813, 0.02])
    np.testing.assert_array_equal(split_conformal_pvalues(scores, calibration), [0.75, 0.50, 0.25])


def test_duckdb_matches_numpy_on_scores_alerts_and_ranked_drivers() -> None:
    reference = np.array([[10, 10, 0, 0]])
    calibration = np.array([[5, 5, 0, 0], [5, 3, 2, 0], [5, 3, 0, 2]])
    test = np.array([[5, 5, 0, 0], [0, 0, 5, 5], [1, 0, 1, 3]])
    alpha, top_k = 0.25, 2
    q = reference_q(reference)
    scores = pearson_score(test, q)
    p_values = split_conformal_pvalues(scores, pearson_score(calibration, q))
    drivers = topk_increasing_drivers(test, q, top_k)
    assert [[category for category, _ in row] for row in drivers] == [[0, 1], [2, 3], [3, 2]]

    sql = Path(__file__).resolve().parents[1] / "sql" / "rankshift.sql"
    with duckdb.connect() as connection:
        connection.execute("CREATE TABLE events(role VARCHAR, w BIGINT, cat BIGINT)")
        connection.executemany("INSERT INTO events VALUES (?, ?, ?)", [
            (role, window, category)
            for role, matrix in (("ref", reference), ("cal", calibration), ("test", test))
            for window, counts in enumerate(matrix)
            for category, count in enumerate(counts)
            for _ in range(count)
        ])
        actual = connection.execute(sql.read_text(), {
            "category_count": reference.shape[1], "tau": 1.0,
            "score_key_decimals": 6, "top_k": top_k, "alpha": alpha,
        }).fetchall()

    expected = [
        (window, scores[window], p_values[window], p_values[window] <= alpha, category, cell, rank)
        for window, row in enumerate(drivers)
        for rank, (category, cell) in enumerate(row, 1)
    ]
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
