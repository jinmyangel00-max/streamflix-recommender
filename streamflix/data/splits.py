"""Particiones temporales por usuario, sin fuga de informacion."""

from __future__ import annotations

import numpy as np
import pandas as pd


def temporal_split(
    interactions: pd.DataFrame, test_fraction: float = 0.2, min_train: int = 5
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa las ultimas interacciones de cada usuario como test.

    Es la particion correcta para un recomendador: el modelo se entrena con el
    pasado y se evalua con lo que el usuario consumio despues.
    """
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction debe estar entre 0 y 1")

    ordered = interactions.sort_values(["user_id", "timestamp"], kind="mergesort").reset_index(drop=True)
    counts = ordered.groupby("user_id")["movie_id"].transform("size").to_numpy()
    n_test = np.maximum(1, np.rint(counts * test_fraction)).astype(int)
    n_test = np.minimum(n_test, counts - min_train)
    n_test = np.maximum(n_test, 0)
    rank = ordered.groupby("user_id").cumcount().to_numpy()
    is_test = rank >= (counts - n_test)

    return ordered.loc[~is_test].reset_index(drop=True), ordered.loc[is_test].reset_index(drop=True)


def user_train_test_split(
    interactions: pd.DataFrame,
    test_fraction: float = 0.2,
    min_train: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Alias explicito de :func:`temporal_split`."""
    return temporal_split(interactions, test_fraction=test_fraction, min_train=min_train)
