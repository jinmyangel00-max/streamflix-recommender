"""Carga de datasets externos (MovieLens opcional)."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from streamflix.data.schema import StreamFlixData


def load_movielens(directory: str | Path) -> StreamFlixData:
    """Carga MovieLens ``ml-latest-small`` (ratings.csv + movies.csv).

    Las columnas se adaptan al esquema de StreamFlix. Al no existir datos
    latentes, ``ground_truth`` queda vacio y la simulacion A/B se limita a
    metricas observadas.
    """
    directory = Path(directory)
    ratings_path = directory / "ratings.csv"
    movies_path = directory / "movies.csv"
    if not ratings_path.exists() or not movies_path.exists():
        raise FileNotFoundError(
            f"Faltan ratings.csv/movies.csv en {directory}. "
            "Descarga MovieLens ml-latest-small desde https://grouplens.org/datasets/movielens/"
        )

    ratings = pd.read_csv(ratings_path)
    movies_raw = pd.read_csv(movies_path)

    year = movies_raw["title"].str.extract(r"\((\d{4})\)\s*$")[0]
    clean_title = movies_raw["title"].str.replace(r"\s*\(\d{4}\)\s*$", "", regex=True)
    movies = pd.DataFrame(
        {
            "movie_id": movies_raw["movieId"].astype(int),
            "title": clean_title,
            "year": pd.to_numeric(year, errors="coerce").fillna(1990).astype(int),
            "genres": movies_raw["genres"].str.replace("(no genres listed)", "Drama", regex=False).str.replace(
                "|", "|", regex=False
            ),
            "director": "Desconocido",
            "main_cast": "Desconocido",
            "duration_min": 100,
            "language": "Desconocido",
            "maturity": "Desconocido",
        }
    )
    stats = ratings.groupby("movieId").agg(avg=("rating", "mean"), count=("rating", "count"))
    movies["quality"] = movies["movie_id"].map(stats["avg"]).fillna(3.5) / 5.0
    popularity = movies["movie_id"].map(stats["count"]).fillna(0)
    movies["popularity"] = (popularity / max(popularity.max(), 1)).clip(0.01, 1.0)

    users_ids = sorted(ratings["userId"].unique())
    users = pd.DataFrame(
        {
            "user_id": users_ids,
            "country": "Desconocido",
            "plan": "Desconocido",
            "signup_date": pd.Timestamp("2020-01-01"),
            "age": 30,
            "activity_level": "Media",
        }
    )
    interactions = pd.DataFrame(
        {
            "user_id": ratings["userId"].astype(int),
            "movie_id": ratings["movieId"].astype(int),
            "timestamp": pd.to_datetime(ratings["timestamp"], unit="s"),
            "rating": ratings["rating"].round().astype(int),
            "completion_pct": np.clip(ratings["rating"] / 5.0, 0.05, 1.0),
            "minutes_watched": np.clip(ratings["rating"] / 5.0, 0.05, 1.0) * 100,
            "device": "TV",
        }
    )

    genres = sorted({g for value in movies["genres"] for g in value.split("|") if g})
    data = StreamFlixData(
        users=users, movies=movies, interactions=interactions, genres=genres, ground_truth={}
    )
    data.validate()
    return data
