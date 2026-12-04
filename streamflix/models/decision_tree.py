"""Arbol de decision CART para decidir si una pelicula gustara al usuario."""

from __future__ import annotations

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from streamflix.features.store import FeatureStore, build_feature_store
from streamflix.models.base import Recommender

# Fraccion final del historial de train que se reserva para etiquetas del arbol.
# Las features se calculan con el tramo anterior, evitando fuga de informacion.
TREE_LABEL_FRACTION = 0.15


class DecisionTreeRecommender(Recommender):
    name = "Arbol de decision (CART)"

    def __init__(self, config, store: FeatureStore, base: Recommender | None = None):
        super().__init__(config, store)
        self.base = base
        self.model: DecisionTreeClassifier | None = None
        self.training_rows = 0
        self.positive_rate = 0.0

    def fit(self) -> "DecisionTreeRecommender":
        from streamflix.data.splits import temporal_split

        history, labels = temporal_split(
            self.store.train, test_fraction=TREE_LABEL_FRACTION, min_train=10
        )
        # Las features del arbol se calculan con el historial previo (sin las
        # interacciones que se usan como etiqueta).
        inner_store = build_feature_store(self.store.data, history)
        user_idx = labels["user_id"].map(inner_store.user_position).to_numpy(dtype=np.int32)
        movie_idx = labels["movie_id"].map(inner_store.movie_position).to_numpy(dtype=np.int32)

        features = inner_store.pair_features(user_idx, movie_idx)
        target = (labels["rating"].to_numpy() >= 4).astype(int)
        self.model = DecisionTreeClassifier(
            max_depth=self.config.tree_max_depth,
            min_samples_leaf=self.config.tree_min_samples_leaf,
            ccp_alpha=self.config.tree_ccp_alpha,
            random_state=self.config.seed,
        )
        self.model.fit(features, target)
        self.training_rows = int(len(labels))
        self.positive_rate = float(target.mean())
        return self

    def predict_proba(self, user_idx: np.ndarray, movie_idx: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("El arbol no esta entrenado")
        features = self.store.pair_features(user_idx, movie_idx)
        return self.model.predict_proba(features)[:, 1]

    def feature_importances(self) -> dict[str, float]:
        if self.model is None:
            return {}
        return {
            name: float(value)
            for name, value in zip(self.store_pair_feature_names(), self.model.feature_importances_)
        }

    @staticmethod
    def store_pair_feature_names() -> list[str]:
        from streamflix.features.store import PAIR_FEATURE_NAMES

        return PAIR_FEATURE_NAMES

    def score_users(self, user_idx: np.ndarray) -> np.ndarray:
        idx = np.asarray(user_idx, dtype=np.int32)
        if self.base is not None:
            base_scores = self.base.score_users(idx)
        else:
            base_scores = np.tile(self.store.movie_features.popularity, (len(idx), 1))

        result = np.full((len(idx), self.store.n_movies), -np.inf, dtype=np.float64)
        for row, user in enumerate(idx):
            candidates = self.store.candidate_indices(user, base_scores[row], self.config.candidate_pool)
            proba = self.predict_proba(
                np.full(len(candidates), user, dtype=np.int32), candidates
            )
            result[row, candidates] = proba
        return result
