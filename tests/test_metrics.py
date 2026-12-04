"""Pruebas de metricas de ranking."""

from __future__ import annotations

import numpy as np

from streamflix.evaluation.metrics import (
    average_precision_at_k,
    catalog_coverage,
    intra_list_diversity,
    mae,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    rmse,
)


def test_precision_recall():
    recs = [1, 2, 3, 4]
    relevant = {2, 4, 9}
    assert precision_at_k(recs, relevant, 2) == 0.5
    assert recall_at_k(recs, relevant, 4) == 2 / 3
    assert recall_at_k(recs, set(), 4) == 0.0


def test_ndcg_perfect_and_worst():
    relevant = {1, 2}
    assert ndcg_at_k([1, 2], relevant, 2) == 1.0
    assert ndcg_at_k([3, 4], relevant, 2) == 0.0


def test_average_precision():
    assert average_precision_at_k([1, 2, 3], {1, 3}, 3) == (1 + 2 / 3) / 2


def test_coverage_and_diversity():
    assert catalog_coverage([[1, 2], [2, 3]], 4) == 0.75
    genres = np.array([[1, 0], [1, 0], [0, 1]], dtype=float)
    assert intra_list_diversity([[0, 2]], genres) == 1.0
    assert intra_list_diversity([[0, 1]], genres) == 0.0


def test_rmse_mae():
    actual = np.array([1, 2, 3])
    predicted = np.array([1, 2, 5])
    assert rmse(actual, predicted) == np.sqrt(4 / 3)
    assert mae(actual, predicted) == 2 / 3
