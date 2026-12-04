"""Sistema hibrido con re-ranking por arbol y seleccion recursiva."""

from __future__ import annotations

import numpy as np

from streamflix.models.base import Recommendation, Recommender, minmax_rows
from streamflix.models.collaborative import UserKNNRecommender
from streamflix.models.content_based import ContentBasedRecommender
from streamflix.models.decision_tree import DecisionTreeRecommender
from streamflix.models.matrix_factorization import SVDRecommender
from streamflix.ranking.recursive import (
    build_recommendation_tree,
    explain_recursive,
    prune_tree,
    top_k_recursive,
)


class HybridRecommender(Recommender):
    name = "Hibrido (contenido + colaborativo + arbol)"

    def fit(self) -> "HybridRecommender":
        self.content = ContentBasedRecommender(self.config, self.store).fit()
        self.collaborative = UserKNNRecommender(self.config, self.store).fit()
        self.svd = SVDRecommender(self.config, self.store).fit()
        self.tree = DecisionTreeRecommender(self.config, self.store, base=self.content).fit()
        total = (
            self.config.weight_content
            + self.config.weight_collaborative
            + self.config.weight_svd
        )
        if total <= 0:
            raise ValueError("Los pesos del hibrido deben sumar mas que cero")
        self.weights = np.array(
            [
                self.config.weight_content,
                self.config.weight_collaborative,
                self.config.weight_svd,
            ],
            dtype=np.float64,
        ) / total
        return self

    def _base_scores(self, user_idx: np.ndarray) -> np.ndarray:
        content = minmax_rows(self.content.score_users(user_idx))
        collaborative = minmax_rows(self.collaborative.score_users(user_idx))
        svd = minmax_rows(self.svd.score_users(user_idx))
        return (
            self.weights[0] * content
            + self.weights[1] * collaborative
            + self.weights[2] * svd
        )

    def score_users(self, user_idx: np.ndarray) -> np.ndarray:
        idx = np.asarray(user_idx, dtype=np.int32)
        base = self._base_scores(idx)
        result = np.full_like(base, -np.inf, dtype=np.float64)
        rerank_weight = float(np.clip(self.config.tree_rerank_weight, 0.0, 1.0))

        for row, user in enumerate(idx):
            candidates = self.store.candidate_indices(user, base[row], self.config.candidate_pool)
            base_values = base[row, candidates]
            low, high = base_values.min(), base_values.max()
            normalized = (
                np.full_like(base_values, 0.5)
                if high - low < 1e-12
                else (base_values - low) / (high - low)
            )
            proba = self.tree.predict_proba(
                np.full(len(candidates), user, dtype=np.int32), candidates
            )
            result[row, candidates] = (1 - rerank_weight) * normalized + rerank_weight * proba
        return result

    def recommend(self, user_id: int, k: int = 10) -> list[Recommendation]:
        user_idx = self.store.user_index(user_id)
        scores = self.score_users(np.array([user_idx], dtype=np.int32))[0]
        scores[self.store.seen_movies(user_idx)] = -np.inf
        tree = build_recommendation_tree(self.store, user_idx, scores)
        tree = prune_tree(tree, min_score=float(np.min(scores[np.isfinite(scores)])), max_depth=3)
        if tree is None:
            return []
        leaves = top_k_recursive(tree, k)

        movies = self.store.data.movies
        results = []
        for leaf in leaves:
            row = movies.iloc[int(leaf.movie_idx)]
            explanation = " > ".join(
                part.split(": ", 1)[1]
                for part in (explain_recursive(tree, int(leaf.movie_idx)) or [])
            )
            results.append(
                Recommendation(
                    movie_id=int(row["movie_id"]),
                    title=str(row["title"]),
                    genres=str(row["genres"]),
                    year=int(row["year"]),
                    score=float(leaf.score),
                    explanation=explanation,
                )
            )
        return results

    def explain(self, user_id: int, movie_id: int) -> list[str] | None:
        user_idx = self.store.user_index(user_id)
        scores = self.score_users(np.array([user_idx], dtype=np.int32))[0]
        tree = build_recommendation_tree(self.store, user_idx, scores)
        return explain_recursive(tree, self.store.movie_index(movie_id))
