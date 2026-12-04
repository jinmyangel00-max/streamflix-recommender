"""Pruebas de particiones temporales y ausencia de fuga de datos."""

from __future__ import annotations

import numpy as np
import pandas as pd

from streamflix.data.splits import temporal_split


def _interactions() -> pd.DataFrame:
    rows = []
    for user in (1, 2, 3):
        for position in range(10):
            rows.append(
                {
                    "user_id": user,
                    "movie_id": user * 100 + position,
                    "timestamp": pd.Timestamp("2024-01-01") + pd.Timedelta(days=position),
                    "rating": 4,
                }
            )
    return pd.DataFrame(rows)


def test_split_uses_last_interactions():
    train, test = temporal_split(_interactions(), test_fraction=0.2, min_train=5)
    for user in (1, 2, 3):
        user_test = test[test["user_id"] == user]
        user_train = train[train["user_id"] == user]
        assert len(user_test) == 2
        assert user_test["timestamp"].min() > user_train["timestamp"].max()
        assert not set(user_test["movie_id"]) & set(user_train["movie_id"])


def test_split_respects_min_train():
    interactions = _interactions()
    train, test = temporal_split(interactions, test_fraction=0.9, min_train=8)
    assert len(train[train["user_id"] == 1]) == 8
    assert len(test[test["user_id"] == 1]) == 2


def test_no_user_lost():
    train, test = temporal_split(_interactions())
    assert set(train["user_id"]) == set(test["user_id"]) == {1, 2, 3}
