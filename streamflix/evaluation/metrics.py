"""Metricas de ranking y de prediccion de ratings."""

from __future__ import annotations

import numpy as np


def precision_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    if k <= 0:
        return 0.0
    hits = sum(1 for item in recommended[:k] if item in relevant)
    return hits / k


def recall_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for item in recommended[:k] if item in relevant)
    return hits / len(relevant)


def average_precision_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    hits = 0
    score = 0.0
    for position, item in enumerate(recommended[:k], start=1):
        if item in relevant:
            hits += 1
            score += hits / position
    return score / min(len(relevant), k)


def ndcg_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    gains = np.array([1.0 if item in relevant else 0.0 for item in recommended[:k]])
    discounts = 1.0 / np.log2(np.arange(2, len(gains) + 2))
    dcg = float((gains * discounts).sum())
    ideal = np.ones(min(len(relevant), k))
    idcg = float((ideal / np.log2(np.arange(2, len(ideal) + 2))).sum())
    return dcg / idcg if idcg > 0 else 0.0


def catalog_coverage(all_recommendations: list[list[int]], n_items: int) -> float:
    if not all_recommendations or n_items == 0:
        return 0.0
    unique = {item for recs in all_recommendations for item in recs}
    return len(unique) / n_items


def novelty(
    all_recommendations: list[list[int]], popularity: np.ndarray, epsilon: float = 1e-9
) -> float:
    """Autoinformacion media: mas alto = menos dependiente de los exitos."""
    if not all_recommendations:
        return 0.0
    values = [
        -np.log2(float(popularity[item]) + epsilon)
        for recs in all_recommendations
        for item in recs
    ]
    return float(np.mean(values)) if values else 0.0


def intra_list_diversity(
    all_recommendations: list[list[int]], genre_matrix: np.ndarray
) -> float:
    """1 - Jaccard de generos medio entre pares de la misma lista."""
    scores = []
    for recs in all_recommendations:
        if len(recs) < 2:
            continue
        pair_scores = []
        for i in range(len(recs)):
            for j in range(i + 1, len(recs)):
                a = set(np.flatnonzero(genre_matrix[recs[i]]))
                b = set(np.flatnonzero(genre_matrix[recs[j]]))
                union = a | b
                if union:
                    pair_scores.append(1.0 - len(a & b) / len(union))
        if pair_scores:
            scores.append(float(np.mean(pair_scores)))
    return float(np.mean(scores)) if scores else 0.0


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))
