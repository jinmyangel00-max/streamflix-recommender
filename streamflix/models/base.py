"""Interfaz comun de los recomendadores."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from streamflix.config import Config
from streamflix.features.store import FeatureStore


@dataclass
class Recommendation:
    movie_id: int
    title: str
    genres: str
    year: int
    score: float
    explanation: str = ""


class Recommender:
    """Todos los modelos exponen ``score_users`` y ``recommend``."""

    name = "modelo"

    def __init__(self, config: Config, store: FeatureStore):
        self.config = config
        self.store = store

    def fit(self) -> "Recommender":
        return self

    def score_users(self, user_idx: np.ndarray) -> np.ndarray:
        """Matriz (n_usuarios, n_peliculas) con puntajes crudos."""
        raise NotImplementedError

    def recommend(self, user_id: int, k: int = 10) -> list[Recommendation]:
        user_idx = self.store.user_index(user_id)
        scores = self.score_users(np.array([user_idx], dtype=np.int32))[0].astype(np.float64)
        scores[self.store.seen_movies(user_idx)] = -np.inf

        valid = np.isfinite(scores)
        if valid.sum() == 0:
            return []
        k = min(k, int(valid.sum()))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]

        movies = self.store.data.movies
        results = []
        for movie_idx in top:
            row = movies.iloc[int(movie_idx)]
            results.append(
                Recommendation(
                    movie_id=int(row["movie_id"]),
                    title=str(row["title"]),
                    genres=str(row["genres"]),
                    year=int(row["year"]),
                    score=float(scores[movie_idx]),
                )
            )
        return results


def minmax_rows(matrix: np.ndarray) -> np.ndarray:
    """Normaliza cada fila a [0, 1] ignorando -inf (candidatos descartados)."""
    result = np.full_like(matrix, -np.inf, dtype=np.float64)
    for row in range(matrix.shape[0]):
        values = matrix[row]
        valid = np.isfinite(values)
        if not valid.any():
            continue
        low, high = values[valid].min(), values[valid].max()
        if high - low < 1e-12:
            result[row, valid] = 0.5
        else:
            result[row, valid] = (values[valid] - low) / (high - low)
    return result
