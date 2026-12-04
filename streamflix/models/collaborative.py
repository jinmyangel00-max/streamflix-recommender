"""Filtrado colaborativo usuario-usuario con similitud coseno sobre desvíos."""

from __future__ import annotations

import numpy as np

from streamflix.models.base import Recommender


class UserKNNRecommender(Recommender):
    name = "Colaborativo (usuarios similares)"

    def fit(self) -> "UserKNNRecommender":
        store = self.store
        n_users, n_movies = store.n_users, store.n_movies
        matrix = np.zeros((n_users, n_movies), dtype=np.float32)
        user_idx = store.train["user_id"].map(store.user_position).to_numpy(dtype=np.int32)
        movie_idx = store.train["movie_id"].map(store.movie_position).to_numpy(dtype=np.int32)
        matrix[user_idx, movie_idx] = store.train["rating"].to_numpy(dtype=np.float32)
        rated = matrix > 0

        counts = rated.sum(axis=1).astype(np.float32)
        means = np.divide(
            matrix.sum(axis=1),
            counts,
            out=np.full(n_users, float(store.train["rating"].mean()), dtype=np.float32),
            where=counts > 0,
        )
        self.user_mean = means
        self.deviations = np.where(rated, matrix - means[:, None], 0.0).astype(np.float32)
        self.norms = np.sqrt((self.deviations**2).sum(axis=1)).astype(np.float32)
        self.norms[self.norms == 0] = 1.0
        self.rated = rated
        return self

    def score_users(self, user_idx: np.ndarray) -> np.ndarray:
        idx = np.asarray(user_idx, dtype=np.int32)
        deviations = self.deviations
        sims = deviations[idx] @ deviations.T
        sims /= self.norms[idx, None] * self.norms[None, :] + 1e-8
        sims[np.arange(len(idx)), idx] = 0.0
        np.clip(sims, 0.0, None, out=sims)

        k = min(self.config.knn_neighbors, sims.shape[1] - 1)
        if k > 0:
            threshold = np.partition(sims, -k, axis=1)[:, -k][:, None]
            sims[sims < threshold] = 0.0

        denominator = sims.sum(axis=1, keepdims=True) + 1e-8
        scores = self.user_mean[idx, None] + (sims @ deviations) / denominator
        return np.clip(scores, 0.5, 5.0)

    def predict_ratings(self, user_idx: np.ndarray, movie_idx: np.ndarray) -> np.ndarray:
        scores = self.score_users(np.asarray(user_idx, dtype=np.int32))
        return scores[np.arange(len(movie_idx)), np.asarray(movie_idx, dtype=np.int32)]
