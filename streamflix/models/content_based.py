"""Filtrado basado en contenido: TF-IDF de las peliculas y perfil del usuario."""

from __future__ import annotations

import numpy as np

from streamflix.models.base import Recommender


class ContentBasedRecommender(Recommender):
    name = "Contenido (TF-IDF + coseno)"

    def fit(self) -> "ContentBasedRecommender":
        self.movie_matrix = self.store.movie_features.tfidf
        self.profiles = self.store.user_features.profile
        return self

    def score_users(self, user_idx: np.ndarray) -> np.ndarray:
        profiles = self.profiles[user_idx]
        scores = profiles @ self.movie_matrix.T
        return np.asarray(scores.todense(), dtype=np.float64)
