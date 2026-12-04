"""Evaluacion comparativa de modelos sobre el conjunto temporal de test."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from streamflix.config import Config
from streamflix.data.schema import StreamFlixData
from streamflix.evaluation.metrics import (
    average_precision_at_k,
    catalog_coverage,
    intra_list_diversity,
    mae,
    ndcg_at_k,
    novelty,
    precision_at_k,
    recall_at_k,
    rmse,
)
from streamflix.features.store import FeatureStore


def select_evaluation_users(test: pd.DataFrame, n_users: int, seed: int) -> list[int]:
    """Usuarios con al menos una pelicula relevante (rating >= 4) en test."""
    liked = test[test["rating"] >= 4].groupby("user_id").size()
    eligible = liked[liked >= 1].index.to_numpy()
    if len(eligible) == 0:
        return []
    rng = np.random.default_rng(seed)
    size = min(n_users, len(eligible))
    return sorted(rng.choice(eligible, size=size, replace=False).tolist())


def evaluate_models(
    models: dict,
    data: StreamFlixData,
    store: FeatureStore,
    test: pd.DataFrame,
    config: Config,
    k: int = 10,
) -> dict:
    """Calcula metricas de ranking, cobertura, novedad, diversidad y tiempos."""
    users = select_evaluation_users(test, config.n_eval_users, config.seed)
    if not users:
        raise ValueError("No hay usuarios evaluables en el conjunto de test")

    relevant = {
        int(uid): set(group.loc[group["rating"] >= 4, "movie_id"].astype(int))
        for uid, group in test[test["user_id"].isin(users)].groupby("user_id")
    }
    popularity = store.movie_features.popularity
    genre_matrix = store.movie_features.genre_matrix
    k_max = max(k, 20)

    table_rows = []
    per_user: dict[str, dict[str, np.ndarray]] = {}
    recommendation_lists: dict[str, list[list[int]]] = {}

    for model_name, model in models.items():
        lists: list[list[int]] = []
        metrics = {
            "precision@5": [],
            "recall@10": [],
            "ndcg@10": [],
            "map@10": [],
            "hit_rate@10": [],
        }
        genre_indices: list[list[int]] = []
        started = time.perf_counter()

        for user_id in users:
            recommendations = model.recommend(user_id, k_max)
            ids = [rec.movie_id for rec in recommendations][:k_max]
            lists.append(ids[:k])
            relevant_items = relevant.get(user_id, set())
            metrics["precision@5"].append(precision_at_k(ids, relevant_items, 5))
            metrics["recall@10"].append(recall_at_k(ids, relevant_items, 10))
            metrics["ndcg@10"].append(ndcg_at_k(ids, relevant_items, 10))
            metrics["map@10"].append(average_precision_at_k(ids, relevant_items, 10))
            metrics["hit_rate@10"].append(1.0 if set(ids[:10]) & relevant_items else 0.0)
            genre_indices.append([store.movie_position[mid] for mid in ids if mid in store.movie_position])

        elapsed = time.perf_counter() - started
        per_user[model_name] = {key: np.asarray(value) for key, value in metrics.items()}
        recommendation_lists[model_name] = lists

        table_rows.append(
            {
                "modelo": model_name,
                "precision@5": float(np.mean(metrics["precision@5"])),
                "recall@10": float(np.mean(metrics["recall@10"])),
                "ndcg@10": float(np.mean(metrics["ndcg@10"])),
                "map@10": float(np.mean(metrics["map@10"])),
                "hit_rate@10": float(np.mean(metrics["hit_rate@10"])),
                "cobertura": catalog_coverage(lists, store.n_movies),
                "novedad": novelty(genre_indices, popularity),
                "diversidad": intra_list_diversity(genre_indices, genre_matrix),
                "ms_por_usuario": elapsed * 1000 / len(users),
            }
        )

    rating_rows = []
    eval_test = test[test["user_id"].isin(users)]
    user_idx = eval_test["user_id"].map(store.user_position).to_numpy(dtype=np.int32)
    movie_idx = eval_test["movie_id"].map(store.movie_position).to_numpy(dtype=np.int32)
    actual = eval_test["rating"].to_numpy(dtype=np.float32)

    global_mean = float(store.train["rating"].mean())
    rating_rows.append(
        {
            "modelo": "Media global (referencia)",
            "rmse": rmse(actual, np.full_like(actual, global_mean)),
            "mae": mae(actual, np.full_like(actual, global_mean)),
        }
    )
    for model_name, model in models.items():
        if hasattr(model, "predict_ratings"):
            predictions = model.predict_ratings(user_idx, movie_idx)
            rating_rows.append(
                {
                    "modelo": model_name,
                    "rmse": rmse(actual, predictions),
                    "mae": mae(actual, predictions),
                }
            )

    return {
        "users": users,
        "table": pd.DataFrame(table_rows).sort_values("ndcg@10", ascending=False).reset_index(drop=True),
        "per_user": per_user,
        "rating_table": pd.DataFrame(rating_rows),
        "recommendation_lists": recommendation_lists,
        "n_eval_users": len(users),
    }
