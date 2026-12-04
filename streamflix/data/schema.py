"""Esquema de datos y utilidades de persistencia del caso StreamFlix."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

USER_COLUMNS = ["user_id", "country", "plan", "signup_date", "age", "activity_level"]
MOVIE_COLUMNS = [
    "movie_id",
    "title",
    "year",
    "genres",
    "director",
    "main_cast",
    "duration_min",
    "language",
    "maturity",
    "quality",
    "popularity",
]
INTERACTION_COLUMNS = [
    "user_id",
    "movie_id",
    "timestamp",
    "rating",
    "completion_pct",
    "minutes_watched",
    "device",
]


@dataclass
class StreamFlixData:
    """Contenedor unico del dataset sintetico (o de MovieLens como externo).

    ``ground_truth`` solo existe para el dataset sintetico. Guarda los gustos
    latentes que el generador uso para crear las interacciones. Nunca se usa
    para entrenar: sirve para validar que el EDA y los modelos recuperan los
    patrones reales y para la simulacion contrafactual de satisfaccion.
    """

    users: pd.DataFrame
    movies: pd.DataFrame
    interactions: pd.DataFrame
    genres: list[str]
    ground_truth: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        assert not self.users.isna().any().any(), "Hay valores nulos en usuarios"
        assert not self.movies.isna().any().any(), "Hay valores nulos en peliculas"
        assert not self.interactions.isna().any().any(), "Hay valores nulos en interacciones"
        assert self.users["user_id"].is_unique, "user_id duplicado"
        assert self.movies["movie_id"].is_unique, "movie_id duplicado"
        assert self.interactions["rating"].between(1, 5).all(), "Rating fuera de 1..5"
        assert self.interactions["completion_pct"].between(0, 1).all(), "Completion fuera de 0..1"
        assert set(self.interactions["user_id"]).issubset(set(self.users["user_id"]))
        assert set(self.interactions["movie_id"]).issubset(set(self.movies["movie_id"]))
        assert self.interactions.duplicated(["user_id", "movie_id"]).sum() == 0, "Interaccion duplicada"

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.users.to_csv(directory / "users.csv", index=False, encoding="utf-8")
        self.movies.to_csv(directory / "movies.csv", index=False, encoding="utf-8")
        self.interactions.to_csv(directory / "interactions.csv", index=False, encoding="utf-8")

        gt = self.ground_truth
        if gt:
            pd.DataFrame(
                {
                    "user_id": self.users["user_id"],
                    "segment_id": gt["user_segment"],
                    "segment_name": [gt["segment_names"][i] for i in gt["user_segment"]],
                }
            ).to_csv(directory / "users_ground_truth.csv", index=False, encoding="utf-8")
            np.savez_compressed(
                directory / "latent_factors.npz",
                user_genre_affinity=gt["user_genre_affinity"],
                user_quality_sensitivity=gt["user_quality_sensitivity"],
                user_popularity_bias=gt["user_popularity_bias"],
                movie_quality=gt["movie_quality"],
                movie_popularity=gt["movie_popularity"],
                genres=np.array(self.genres, dtype=object),
            )

    @classmethod
    def load(cls, directory: str | Path) -> "StreamFlixData":
        directory = Path(directory)
        users = pd.read_csv(directory / "users.csv", parse_dates=["signup_date"])
        movies = pd.read_csv(directory / "movies.csv")
        interactions = pd.read_csv(directory / "interactions.csv", parse_dates=["timestamp"])
        genres = sorted({g for value in movies["genres"] for g in value.split("|")})

        ground_truth: dict[str, Any] = {}
        latent_path = directory / "latent_factors.npz"
        if latent_path.exists():
            latent = np.load(latent_path, allow_pickle=True)
            gt_users = pd.read_csv(directory / "users_ground_truth.csv")
            ground_truth = {
                "user_genre_affinity": latent["user_genre_affinity"],
                "user_quality_sensitivity": latent["user_quality_sensitivity"],
                "user_popularity_bias": latent["user_popularity_bias"],
                "movie_quality": latent["movie_quality"],
                "movie_popularity": latent["movie_popularity"],
                "user_segment": gt_users["segment_id"].to_numpy(),
                "segment_names": gt_users["segment_name"].unique().tolist(),
            }
            # Reordenar los nombres de segmento en el orden de los ids.
            name_by_id = (
                gt_users.drop_duplicates("segment_id").sort_values("segment_id")["segment_name"].tolist()
            )
            ground_truth["segment_names"] = name_by_id

        return cls(
            users=users,
            movies=movies,
            interactions=interactions,
            genres=genres,
            ground_truth=ground_truth,
        )
