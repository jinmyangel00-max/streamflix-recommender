"""Caracteristicas agregadas de cada usuario.

Aqui vive el "perfil de gusto": afinidad por genero, director, decada,
actividad y el vector TF-IDF ponderado por rating que usa el modelo
content-based.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

from streamflix.features.movie_features import MovieFeatures


@dataclass
class UserFeatures:
    mean_rating: np.ndarray           # (n_users,)
    rating_count: np.ndarray          # (n_users,)
    genre_affinity: np.ndarray        # (n_users, n_genres) rating centrado medio
    top_genres: np.ndarray            # (n_users, 3) indices de genero
    director_affinity: np.ndarray     # (n_users, n_directors)
    profile: sparse.csr_matrix        # (n_users, vocab) perfil TF-IDF
    avg_year: np.ndarray              # anio medio de lo visto
    avg_duration: np.ndarray          # duracion media de lo visto
    decade_preference: np.ndarray     # (n_users, n_decadas)


def build_user_features(
    users: pd.DataFrame,
    movies: pd.DataFrame,
    train: pd.DataFrame,
    movie_features: MovieFeatures,
    genres: list[str],
) -> UserFeatures:
    users = users.reset_index(drop=True)
    movies = movies.reset_index(drop=True)
    n_users = len(users)
    user_position = {int(uid): i for i, uid in enumerate(users["user_id"])}
    movie_position = {int(mid): i for i, mid in enumerate(movies["movie_id"])}

    user_idx = train["user_id"].map(user_position).to_numpy(dtype=np.int32)
    movie_idx = train["movie_id"].map(movie_position).to_numpy(dtype=np.int32)
    ratings = train["rating"].to_numpy(dtype=np.float32)

    global_mean = float(ratings.mean())
    sums = np.bincount(user_idx, weights=ratings, minlength=n_users)
    counts = np.bincount(user_idx, minlength=n_users).astype(np.float32)
    mean_rating = np.divide(sums, counts, out=np.full(n_users, global_mean, dtype=np.float32), where=counts > 0)
    centered = ratings - mean_rating[user_idx]

    # Afinidad por genero: rating centrado medio de lo visto en cada genero.
    affinity_sum = np.zeros((n_users, len(genres)), dtype=np.float32)
    affinity_count = np.zeros((n_users, len(genres)), dtype=np.float32)
    movie_genres = movie_features.genre_matrix[movie_idx]
    for g in range(len(genres)):
        mask = movie_genres[:, g] > 0
        affinity_sum[:, g] = np.bincount(user_idx[mask], weights=centered[mask], minlength=n_users)
        affinity_count[:, g] = np.bincount(user_idx[mask], minlength=n_users)
    genre_affinity = np.divide(
        affinity_sum, affinity_count, out=np.zeros_like(affinity_sum), where=affinity_count > 0
    )
    top_genres = np.argsort(-genre_affinity, axis=1)[:, :3]
    # Los usuarios sin historial no tienen genero favorito: se marcan con -1.
    top_genres[counts == 0] = -1

    # Afinidad por director (0 si el usuario no ha visto nada del director).
    n_directors = int(movie_features.director_index.max()) + 1
    director_sum = np.zeros((n_users, n_directors), dtype=np.float32)
    director_count = np.zeros((n_users, n_directors), dtype=np.float32)
    np.add.at(director_sum, (user_idx, movie_features.director_index[movie_idx]), centered)
    np.add.at(director_count, (user_idx, movie_features.director_index[movie_idx]), 1.0)
    director_affinity = np.divide(
        director_sum, director_count, out=np.zeros_like(director_sum), where=director_count > 0
    )

    # Perfil de contenido: media ponderada de peliculas valoradas. Solo las
    # valoraciones por encima de la media aportan senal positiva.
    weights = np.maximum(ratings - 2.5, 0.0).astype(np.float32)
    rows = np.repeat(np.arange(len(train)), 1)
    weight_matrix = sparse.csr_matrix((weights, (user_idx, movie_idx)), shape=(n_users, len(movies)))
    profile = weight_matrix @ movie_features.tfidf
    # Usuarios sin valoraciones positivas: usan la media de lo que han visto.
    empty = np.asarray(profile.sum(axis=1)).ravel() == 0
    if empty.any():
        fallback_weights = np.where(empty[user_idx], 1.0, 0.0).astype(np.float32)
        fallback = sparse.csr_matrix(
            (fallback_weights, (user_idx, movie_idx)), shape=(n_users, len(movies))
        )
        profile = profile + fallback @ movie_features.tfidf
    profile = sparse.csr_matrix(profile)
    norms = np.sqrt(np.asarray(profile.multiply(profile).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    profile = sparse.diags(1.0 / norms) @ profile

    years = movies["year"].to_numpy(dtype=np.float32)
    durations = movies["duration_min"].to_numpy(dtype=np.float32)
    year_sum = np.bincount(user_idx, weights=years[movie_idx], minlength=n_users)
    duration_sum = np.bincount(user_idx, weights=durations[movie_idx], minlength=n_users)
    avg_year = np.divide(year_sum, counts, out=np.full(n_users, 2005.0), where=counts > 0)
    avg_duration = np.divide(
        duration_sum, counts, out=np.full(n_users, float(np.mean(durations))), where=counts > 0
    )

    decades = np.arange(1980, 2030, 10)
    decade_preference = np.zeros((n_users, len(decades)), dtype=np.float32)
    movie_decade = (years // 10) * 10
    decade_pos = np.clip(((movie_decade - 1980) // 10).astype(int), 0, len(decades) - 1)
    np.add.at(decade_preference, (user_idx, decade_pos[movie_idx]), 1.0)
    decade_preference = decade_preference / np.maximum(counts[:, None], 1.0)

    return UserFeatures(
        mean_rating=mean_rating,
        rating_count=counts,
        genre_affinity=genre_affinity,
        top_genres=top_genres,
        director_affinity=director_affinity,
        profile=profile,
        avg_year=avg_year,
        avg_duration=avg_duration,
        decade_preference=decade_preference,
    )
