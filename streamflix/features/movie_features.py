"""Caracteristicas del catalogo de peliculas.

Combina variables categoricas (generos, decada, director) en una matriz TF-IDF
que alimenta el modelo content-based, y calcula estadisticas observadas en el
conjunto de entrenamiento (rating medio, popularidad empirica).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass
class MovieFeatures:
    genre_matrix: np.ndarray          # (n_movies, n_genres) binaria
    genre_norm: np.ndarray            # filas normalizadas para similitud
    tfidf: sparse.csr_matrix          # (n_movies, vocabulario) normalizada L2
    mean_rating: np.ndarray           # rating medio observado en train
    rating_count: np.ndarray          # numero de ratings en train
    popularity: np.ndarray            # popularidad empirica normalizada 0-1
    director_index: np.ndarray        # indice entero de director por pelicula
    decade: np.ndarray                # decada de estreno


def build_movie_features(
    movies: pd.DataFrame,
    train: pd.DataFrame,
    genres: list[str],
) -> MovieFeatures:
    movies = movies.reset_index(drop=True)
    genre_index = {genre: i for i, genre in enumerate(genres)}
    n_movies = len(movies)
    movie_position = {int(mid): i for i, mid in enumerate(movies["movie_id"])}

    genre_matrix = np.zeros((n_movies, len(genres)), dtype=np.float32)
    for row, value in enumerate(movies["genres"]):
        for genre in str(value).split("|"):
            if genre in genre_index:
                genre_matrix[row, genre_index[genre]] = 1.0
    genre_norm = genre_matrix / np.maximum(genre_matrix.sum(axis=1, keepdims=True), 1.0)
    decade = (movies["year"].to_numpy() // 10) * 10

    docs = []
    for row in range(n_movies):
        # Generos + decada + idioma: atributos estables que generalizan mejor que
        # un token unico de director (que solo aparece en su propia filmografia).
        tokens = [f"genero_{g}" for g in str(movies.loc[row, "genres"]).split("|") if g]
        tokens.extend([f"decada_{decade[row]}"] * 2)
        tokens.append(f"idioma_{str(movies.loc[row, 'language']).lower()}")
        docs.append(" ".join(tokens))
    vectorizer = TfidfVectorizer(token_pattern=r"\S+", lowercase=True)
    tfidf = vectorizer.fit_transform(docs).astype(np.float32)

    stats = train.groupby("movie_id")["rating"].agg(["mean", "count"])
    global_mean = float(train["rating"].mean())
    mean_rating = np.full(n_movies, global_mean, dtype=np.float32)
    rating_count = np.zeros(n_movies, dtype=np.float32)
    for movie_id, row_stats in stats.iterrows():
        pos = movie_position.get(int(movie_id))
        if pos is not None:
            mean_rating[pos] = row_stats["mean"]
            rating_count[pos] = row_stats["count"]
    popularity = rating_count / max(rating_count.max(), 1.0)

    director_ids = {name: i for i, name in enumerate(sorted(movies["director"].astype(str).unique()))}
    director_index = movies["director"].astype(str).map(director_ids).to_numpy(dtype=np.int32)

    return MovieFeatures(
        genre_matrix=genre_matrix,
        genre_norm=genre_norm,
        tfidf=tfidf,
        mean_rating=mean_rating,
        rating_count=rating_count,
        popularity=popularity,
        director_index=director_index,
        decade=decade,
    )
