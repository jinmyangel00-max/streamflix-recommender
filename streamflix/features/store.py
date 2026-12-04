"""Feature store: unico punto de acceso a caracteristicas y features por par."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from streamflix.data.schema import StreamFlixData
from streamflix.features.movie_features import MovieFeatures, build_movie_features
from streamflix.features.user_features import UserFeatures, build_user_features

PAIR_FEATURE_NAMES = [
    "afinidad_genero",
    "coincidencia_generos_top",
    "rating_medio_pelicula",
    "log_ratings_pelicula",
    "popularidad_pelicula",
    "distancia_anio",
    "distancia_duracion",
    "afinidad_director",
    "rating_medio_usuario",
    "log_ratings_usuario",
]


@dataclass
class FeatureStore:
    data: StreamFlixData
    train: pd.DataFrame
    movie_features: MovieFeatures
    user_features: UserFeatures
    user_position: dict[int, int] = field(init=False)
    movie_position: dict[int, int] = field(init=False)
    user_ids: np.ndarray = field(init=False)
    movie_ids: np.ndarray = field(init=False)
    history: list[set[int]] = field(init=False)

    def __post_init__(self) -> None:
        self.user_ids = self.data.users["user_id"].to_numpy()
        self.movie_ids = self.data.movies["movie_id"].to_numpy()
        self.user_position = {int(uid): i for i, uid in enumerate(self.user_ids)}
        self.movie_position = {int(mid): i for i, mid in enumerate(self.movie_ids)}
        self.history = [set() for _ in range(len(self.user_ids))]
        for user_id, movie_id in self.train[["user_id", "movie_id"]].itertuples(index=False):
            self.history[self.user_position[int(user_id)]].add(self.movie_position[int(movie_id)])

    @property
    def n_users(self) -> int:
        return len(self.user_ids)

    @property
    def n_movies(self) -> int:
        return len(self.movie_ids)

    def user_index(self, user_id: int) -> int:
        return self.user_position[int(user_id)]

    def movie_index(self, movie_id: int) -> int:
        return self.movie_position[int(movie_id)]

    def seen_movies(self, user_idx: int) -> np.ndarray:
        return np.fromiter(self.history[user_idx], dtype=np.int32)

    def pair_features(self, user_idx: np.ndarray, movie_idx: np.ndarray) -> np.ndarray:
        """Features (n, 10) para el arbol de decision, calculadas solo con train."""
        user_idx = np.asarray(user_idx, dtype=np.int32)
        movie_idx = np.asarray(movie_idx, dtype=np.int32)
        uf = self.user_features
        mf = self.movie_features

        movie_genres = mf.genre_matrix[movie_idx]
        affinity = (movie_genres * uf.genre_affinity[user_idx]).sum(axis=1) / np.maximum(
            movie_genres.sum(axis=1), 1.0
        )
        top = uf.top_genres[user_idx]
        top_match = np.zeros(len(user_idx), dtype=np.float32)
        for slot in range(top.shape[1]):
            column = top[:, slot]
            valid = column >= 0
            safe = np.where(valid, column, 0)
            top_match += np.where(valid, movie_genres[np.arange(len(movie_idx)), safe], 0.0)
        top_match /= top.shape[1]

        year_delta = np.abs(mf.decade[movie_idx] - (uf.avg_year[user_idx] // 10) * 10) / 30.0
        duration_delta = np.abs(
            self.data.movies["duration_min"].to_numpy()[movie_idx] - uf.avg_duration[user_idx]
        ) / 60.0
        director_affinity = uf.director_affinity[user_idx, mf.director_index[movie_idx]]

        return np.column_stack(
            [
                affinity,
                top_match,
                mf.mean_rating[movie_idx],
                np.log1p(mf.rating_count[movie_idx]),
                mf.popularity[movie_idx],
                year_delta,
                duration_delta,
                director_affinity,
                uf.mean_rating[user_idx],
                np.log1p(uf.rating_count[user_idx]),
            ]
        ).astype(np.float32)

    def candidate_indices(self, user_idx: int, scores: np.ndarray, pool: int) -> np.ndarray:
        """Top ``pool`` peliculas no vistas segun un vector de scores."""
        masked = scores.copy()
        seen = self.seen_movies(user_idx)
        masked[seen] = -np.inf
        pool = min(pool, self.n_movies)
        return np.argpartition(-masked, pool - 1)[:pool]

    def genre_names(self, movie_idx: int) -> list[str]:
        return [
            genre
            for genre, present in zip(self.data.genres, self.movie_features.genre_matrix[movie_idx])
            if present > 0
        ]


def build_feature_store(data: StreamFlixData, train: pd.DataFrame) -> FeatureStore:
    movie_features = build_movie_features(data.movies, train, data.genres)
    user_features = build_user_features(data.users, data.movies, train, movie_features, data.genres)
    return FeatureStore(
        data=data,
        train=train,
        movie_features=movie_features,
        user_features=user_features,
    )
