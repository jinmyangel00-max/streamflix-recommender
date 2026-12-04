"""Validacion cruzada de los modelos.

- El arbol de decision se valida con KFold sobre interacciones: cada fold deja
  fuera las interacciones de validacion, de modo que las features del par no
  incluyen su propia etiqueta (sin fuga), pero el usuario conserva el resto de
  su historial (escenario warm-start).
- La prediccion de ratings (SVD) se valida con KFold sobre interacciones.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import KFold

from streamflix.config import Config
from streamflix.data.schema import StreamFlixData
from streamflix.data.splits import temporal_split
from streamflix.evaluation.metrics import mae, rmse
from streamflix.features.store import build_feature_store
from streamflix.models.decision_tree import DecisionTreeRecommender
from streamflix.models.matrix_factorization import SVDRecommender


def cross_validate_tree(
    data: StreamFlixData, config: Config, n_splits: int = 5
) -> dict:
    """KFold sobre interacciones para el arbol (warm-start, sin fuga)."""
    train, _ = temporal_split(data.interactions, test_fraction=config.test_fraction)
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=config.seed)

    rows = []
    for fold, (train_idx, valid_idx) in enumerate(splitter.split(train), start=1):
        fold_train = train.iloc[train_idx]
        fold_valid = train.iloc[valid_idx]
        store = build_feature_store(data, fold_train)
        model = DecisionTreeRecommender(config, store).fit()

        user_idx = fold_valid["user_id"].map(store.user_position).to_numpy(dtype=np.int32)
        movie_idx = fold_valid["movie_id"].map(store.movie_position).to_numpy(dtype=np.int32)
        features = store.pair_features(user_idx, movie_idx)
        target = (fold_valid["rating"].to_numpy() >= 4).astype(int)
        probability = model.model.predict_proba(features)[:, 1]
        prediction = (probability >= 0.5).astype(int)

        rows.append(
            {
                "fold": fold,
                "interacciones_validacion": int(len(fold_valid)),
                "accuracy": float(accuracy_score(target, prediction)),
                "precision": float(precision_score(target, prediction, zero_division=0)),
                "recall": float(recall_score(target, prediction, zero_division=0)),
                "f1": float(f1_score(target, prediction, zero_division=0)),
                "roc_auc": float(roc_auc_score(target, probability)) if len(np.unique(target)) > 1 else float("nan"),
            }
        )

    frame = pd.DataFrame(rows)
    summary = {
        "folds": frame.to_dict(orient="records"),
        "accuracy_mean": float(frame["accuracy"].mean()),
        "accuracy_std": float(frame["accuracy"].std(ddof=1)),
        "f1_mean": float(frame["f1"].mean()),
        "f1_std": float(frame["f1"].std(ddof=1)),
        "roc_auc_mean": float(frame["roc_auc"].mean()),
        "roc_auc_std": float(frame["roc_auc"].std(ddof=1)),
        "n_splits": n_splits,
    }
    return summary


def cross_validate_rating(
    data: StreamFlixData, config: Config, n_splits: int = 5
) -> dict:
    """KFold sobre interacciones para medir RMSE/MAE de SVD."""
    interactions = data.interactions.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=config.seed)

    rows = []
    for fold, (train_idx, valid_idx) in enumerate(splitter.split(interactions), start=1):
        fold_train = interactions.iloc[train_idx]
        fold_valid = interactions.iloc[valid_idx]
        store = build_feature_store(data, fold_train)
        model = SVDRecommender(config, store).fit()

        user_idx = fold_valid["user_id"].map(store.user_position).to_numpy(dtype=np.int32)
        movie_idx = fold_valid["movie_id"].map(store.movie_position).to_numpy(dtype=np.int32)
        predictions = model.predict_ratings(user_idx, movie_idx)
        actual = fold_valid["rating"].to_numpy(dtype=np.float32)

        rows.append(
            {
                "fold": fold,
                "rmse": rmse(actual, predictions),
                "mae": mae(actual, predictions),
                "n_validacion": int(len(fold_valid)),
            }
        )

    frame = pd.DataFrame(rows)
    return {
        "folds": frame.to_dict(orient="records"),
        "rmse_mean": float(frame["rmse"].mean()),
        "rmse_std": float(frame["rmse"].std(ddof=1)),
        "mae_mean": float(frame["mae"].mean()),
        "mae_std": float(frame["mae"].std(ddof=1)),
        "n_splits": n_splits,
    }


def benchmark_inference(model, user_indices: np.ndarray, repeats: int = 3) -> dict:
    """Tiempo medio de puntuar un lote de usuarios (sin incluir entrenamiento)."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model.score_users(user_indices)
        times.append(time.perf_counter() - start)
    return {
        "segundos_por_lote": float(np.mean(times)),
        "usuarios_por_lote": int(len(user_indices)),
        "ms_por_usuario": float(np.mean(times) * 1000 / max(len(user_indices), 1)),
    }
