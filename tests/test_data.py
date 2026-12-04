"""Pruebas del generador y del feature store."""

from __future__ import annotations

import numpy as np

from streamflix.config import Config
from streamflix.data.generator import generate_dataset, relevance_score
from streamflix.features.store import PAIR_FEATURE_NAMES, build_feature_store
from streamflix.data.splits import temporal_split


def _small_config() -> Config:
    return Config(seed=7, n_users=80, n_movies=60, min_interactions=8, max_interactions=20)


def test_generator_schema_and_ranges():
    data = generate_dataset(_small_config())
    assert len(data.users) == 80
    assert len(data.movies) == 60
    assert data.interactions["rating"].between(1, 5).all()
    assert data.interactions["completion_pct"].between(0, 1).all()
    assert data.ground_truth["user_genre_affinity"].shape == (80, len(data.genres))
    assert data.movies["genres"].str.contains(r"\|").any()


def test_relevance_is_bounded():
    data = generate_dataset(_small_config())
    users = np.array([1, 2, 3], dtype=np.int32)
    movies = np.array([1, 2, 3], dtype=np.int32)
    relevance = relevance_score(data, users, movies)
    assert relevance.shape == (3,)
    assert ((relevance >= 0) & (relevance <= 1)).all()


def test_feature_store_pair_features():
    data = generate_dataset(_small_config())
    train, _ = temporal_split(data.interactions, test_fraction=0.2, min_train=4)
    store = build_feature_store(data, train)
    user_idx = np.array([0, 1, 2, 3], dtype=np.int32)
    movie_idx = np.array([0, 5, 10, 15], dtype=np.int32)
    features = store.pair_features(user_idx, movie_idx)
    assert features.shape == (4, len(PAIR_FEATURE_NAMES))
    assert np.isfinite(features).all()
    assert len(store.history[0]) > 0
