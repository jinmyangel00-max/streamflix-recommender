"""Sistema de recomendacion actual de StreamFlix (linea base).

Replica el comportamiento descrito en el caso: rankings generales de
popularidad combinados con los generos mas vistos por el usuario. No usa
similitud entre usuarios ni caracteristicas detalladas.
"""

from __future__ import annotations

import numpy as np

from streamflix.models.base import Recommender


class PopularityRecommender(Recommender):
    name = "Actual (popularidad + genero)"

    def fit(self) -> "PopularityRecommender":
        self.popularity = self.store.movie_features.popularity.astype(np.float32)
        self.genre_matrix = self.store.movie_features.genre_matrix
        return self

    def score_users(self, user_idx: np.ndarray) -> np.ndarray:
        top = self.store.user_features.top_genres[user_idx]
        genre_match = np.zeros((len(user_idx), self.store.n_movies), dtype=np.float32)
        for slot in range(top.shape[1]):
            column = top[:, slot]
            valid = column >= 0
            safe = np.where(valid, column, 0)
            matches = self.genre_matrix[:, safe].T
            genre_match += np.where(valid[:, None], matches, 0.0)
        genre_match /= top.shape[1]
        return 0.60 * self.popularity[None, :] + 0.40 * genre_match
