"""Factorizacion de matrices con SVD truncada para predecir ratings."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds

from streamflix.models.base import Recommender


class SVDRecommender(Recommender):
    name = "SVD (factores latentes)"

    def fit(self) -> "SVDRecommender":
        store = self.store
        user_idx = store.train["user_id"].map(store.user_position).to_numpy(dtype=np.int32)
        movie_idx = store.train["movie_id"].map(store.movie_position).to_numpy(dtype=np.int32)
        ratings = store.train["rating"].to_numpy(dtype=np.float32)

        counts = np.bincount(user_idx, minlength=store.n_users).astype(np.float32)
        sums = np.bincount(user_idx, weights=ratings, minlength=store.n_users)
        self.user_mean = np.divide(
            sums,
            counts,
            out=np.full(store.n_users, float(ratings.mean()), dtype=np.float32),
            where=counts > 0,
        )

        centered = ratings - self.user_mean[user_idx]
        matrix = sparse.csr_matrix((centered, (user_idx, movie_idx)), shape=(store.n_users, store.n_movies))
        k = min(self.config.svd_components, min(matrix.shape) - 1)
        u, s, vt = svds(matrix, k=k, random_state=self.config.seed)
        order = np.argsort(-s)
        self.user_factors = (u[:, order] * s[order]).astype(np.float32)
        self.item_factors = vt[order].astype(np.float32)
        return self

    def score_users(self, user_idx: np.ndarray) -> np.ndarray:
        idx = np.asarray(user_idx, dtype=np.int32)
        scores = self.user_mean[idx, None] + self.user_factors[idx] @ self.item_factors
        return np.clip(scores, 0.5, 5.0)

    def predict_ratings(self, user_idx: np.ndarray, movie_idx: np.ndarray) -> np.ndarray:
        scores = self.score_users(np.asarray(user_idx, dtype=np.int32))
        return scores[np.arange(len(movie_idx)), np.asarray(movie_idx, dtype=np.int32)]
