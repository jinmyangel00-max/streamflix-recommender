"""Generador del dataset sintetico de StreamFlix.

El objetivo no es solo producir filas: se simulan usuarios con gustos latentes
conocidos, sesgo hacia lo popular y sensibilidad a la calidad. Asi podemos
comprobar si el analisis y los modelos recuperan la verdadera estructura de los
datos, algo imposible con datos 100% aleatorios.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from streamflix.config import Config
from streamflix.data.schema import StreamFlixData

GENRES = [
    "Accion",
    "Aventura",
    "Animacion",
    "Ciencia Ficcion",
    "Comedia",
    "Crimen",
    "Documental",
    "Drama",
    "Fantasia",
    "Romance",
    "Terror",
    "Thriller",
]

# Cada segmento representa un "tipo de espectador" con afinidades marcadas.
SEGMENTS: dict[str, dict[str, float]] = {
    "Accion y adrenalina": {
        "Accion": 0.95, "Aventura": 0.75, "Thriller": 0.55, "Crimen": 0.35, "Ciencia Ficcion": 0.30,
    },
    "Ciencia ficcion y fantasia": {
        "Ciencia Ficcion": 0.95, "Fantasia": 0.70, "Aventura": 0.45, "Accion": 0.30,
    },
    "Familiar y animacion": {
        "Animacion": 0.95, "Comedia": 0.65, "Aventura": 0.55, "Fantasia": 0.45,
    },
    "Romance y drama": {
        "Romance": 0.95, "Drama": 0.70, "Comedia": 0.30,
    },
    "Cine de autor": {
        "Drama": 0.90, "Documental": 0.55, "Crimen": 0.30, "Romance": 0.25,
    },
    "Terror y suspenso": {
        "Terror": 0.95, "Thriller": 0.80, "Crimen": 0.35,
    },
    "Thriller y crimen": {
        "Thriller": 0.95, "Crimen": 0.85, "Drama": 0.35, "Accion": 0.25,
    },
    "Comedia ligera": {
        "Comedia": 0.95, "Romance": 0.45, "Animacion": 0.30,
    },
    "Documentales y cultura": {
        "Documental": 0.95, "Drama": 0.25,
    },
    "Aventura epica": {
        "Aventura": 0.95, "Fantasia": 0.60, "Accion": 0.50, "Ciencia Ficcion": 0.35,
    },
    "Drama social": {
        "Drama": 0.95, "Crimen": 0.30, "Documental": 0.25,
    },
    "Espectador mixto": {
        "Accion": 0.55, "Comedia": 0.55, "Drama": 0.50, "Thriller": 0.40, "Aventura": 0.40,
    },
}

FIRST_NAMES = ["Ana", "Luis", "Maria", "Jose", "Sofia", "Diego", "Carmen", "Javier", "Lucia", "Pablo"]
LAST_NAMES = ["Garcia", "Lopez", "Martinez", "Sanchez", "Perez", "Gomez", "Ruiz", "Diaz", "Torres", "Vega"]
COUNTRIES = ["Espana", "Mexico", "Argentina", "Colombia", "Chile", "Peru", "Estados Unidos", "Brasil"]
PLANS = ["Basico", "Estandar", "Premium"]
DEVICES = ["TV", "Movil", "Tablet", "Computadora"]
LANGUAGES = ["Espanol", "Ingles", "Portugues", "Frances"]
MATURITY = ["Todo publico", "7+", "13+", "16+", "18+"]


def _segment_matrix() -> np.ndarray:
    matrix = np.zeros((len(SEGMENTS), len(GENRES)), dtype=np.float32)
    for row, weights in enumerate(SEGMENTS.values()):
        for genre, value in weights.items():
            matrix[row, GENRES.index(genre)] = value
    return matrix


def generate_dataset(config: Config | None = None) -> StreamFlixData:
    """Genera usuarios, catalogo e historial de interacciones."""
    config = config or Config()
    rng = np.random.default_rng(config.seed)
    n_users, n_movies = config.n_users, config.n_movies
    genre_index = {genre: i for i, genre in enumerate(GENRES)}
    segment_matrix = _segment_matrix()

    # ------------------------------------------------------------------ catalogo
    genre_weights = np.array(
        [1.4, 1.0, 0.7, 0.9, 1.3, 0.8, 0.35, 1.2, 0.8, 0.9, 0.7, 1.0], dtype=float
    )
    genre_weights /= genre_weights.sum()
    primary = rng.choice(GENRES, size=n_movies, p=genre_weights)
    years = np.arange(1980, 2026)
    year_p = np.exp((years - 1980) / 22.0)
    year_p /= year_p.sum()

    movie_rows = []
    movie_genres = np.zeros((n_movies, len(GENRES)), dtype=np.float32)
    for idx in range(n_movies):
        chosen = {primary[idx]}
        extra = rng.random() < 0.62
        if extra:
            n_extra = 1 + int(rng.random() < 0.28)
            candidates = [g for g in GENRES if g not in chosen]
            probs = np.array([genre_weights[GENRES.index(g)] for g in candidates], dtype=float)
            probs /= probs.sum()
            for genre in rng.choice(candidates, size=n_extra, replace=False, p=probs):
                chosen.add(str(genre))
        genres = sorted(chosen, key=GENRES.index)
        for genre in genres:
            movie_genres[idx, genre_index[genre]] = 1.0

        quality = float(np.clip(rng.beta(2.2, 2.2), 0.02, 0.98))
        popularity = float(
            np.clip(0.10 + 0.75 * rng.beta(1.15, 3.2) + 0.20 * quality + rng.normal(0, 0.04), 0.02, 1.0)
        )
        year = int(rng.choice(years, p=year_p))
        movie_rows.append(
            {
                "movie_id": idx + 1,
                "title": f"Película {idx + 1:04d}",
                "year": year,
                "genres": "|".join(genres),
                "director": f"Director {int(rng.integers(1, 121)):03d}",
                "main_cast": f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}",
                "duration_min": int(np.clip(rng.normal(105, 18), 72, 195)),
                "language": str(rng.choice(LANGUAGES, p=[0.45, 0.42, 0.08, 0.05])),
                "maturity": str(rng.choice(MATURITY, p=[0.18, 0.22, 0.30, 0.18, 0.12])),
                "quality": round(quality, 4),
                "popularity": round(popularity, 4),
            }
        )
    movies = pd.DataFrame(movie_rows)

    # ------------------------------------------------------------------ usuarios
    segment_idx = rng.integers(0, len(SEGMENTS), size=n_users)
    affinity = 0.78 * segment_matrix[segment_idx] + 0.22 * rng.dirichlet(
        np.full(len(GENRES), 0.65), size=n_users
    )
    affinity = np.clip(affinity, 0.0, 1.0).astype(np.float32)
    quality_sensitivity = np.clip(rng.normal(0.52, 0.16, n_users), 0.10, 0.95).astype(np.float32)
    popularity_bias = np.clip(rng.normal(0.45, 0.20, n_users), 0.05, 0.95).astype(np.float32)
    activity = np.clip(rng.lognormal(4.05, 0.32, n_users), 18, 140)
    signup_days = rng.integers(30, 900, size=n_users)
    today = pd.Timestamp("2026-12-01")

    user_rows = []
    segment_names = list(SEGMENTS)
    for idx in range(n_users):
        user_rows.append(
            {
                "user_id": idx + 1,
                "country": str(rng.choice(COUNTRIES)),
                "plan": str(rng.choice(PLANS, p=[0.25, 0.45, 0.30])),
                "signup_date": today - pd.Timedelta(days=int(signup_days[idx])),
                "age": int(np.clip(rng.normal(34, 11), 16, 78)),
                "activity_level": str(rng.choice(["Baja", "Media", "Alta"], p=[0.30, 0.45, 0.25])),
            }
        )
    users = pd.DataFrame(user_rows)

    # --------------------------------------------------------------- interacciones
    movie_genre_sum = movie_genres.sum(axis=1)
    movie_norm = movie_genres / np.maximum(movie_genre_sum[:, None], 1.0)
    movie_pop = movies["popularity"].to_numpy()
    movie_quality = movies["quality"].to_numpy()

    user_ids: list[int] = []
    movie_ids: list[int] = []
    timestamps: list[pd.Timestamp] = []
    ratings: list[int] = []
    completions: list[float] = []
    minutes: list[float] = []

    for user_idx in range(n_users):
        n = int(np.clip(activity[user_idx], config.min_interactions, config.max_interactions))
        match_all = movie_norm @ affinity[user_idx]
        exposure = 0.55 * movie_pop + 0.44 * match_all + 0.01
        exposure = exposure / exposure.sum()
        chosen = rng.choice(n_movies, size=n, replace=False, p=exposure)

        match = match_all[chosen]
        noise = rng.normal(0, 0.50, size=n)
        score = (
            2.90
            + 1.90 * match
            + 0.80 * quality_sensitivity[user_idx] * (movie_quality[chosen] - 0.5) * 2
            + 0.35 * popularity_bias[user_idx] * (movie_pop[chosen] - 0.5) * 2
            + noise
        )
        user_ratings = np.clip(np.rint(score), 1, 5).astype(int)

        finish_prob = 1.0 / (1.0 + np.exp(-(-0.55 + 5.0 * (match - 0.30) + 1.4 * (movie_quality[chosen] - 0.5))))
        finish = np.clip(finish_prob + rng.normal(0, 0.07, size=n), 0.05, 1.0)

        start = users.loc[user_idx, "signup_date"]
        offsets = rng.integers(0, max(1, (today - start).days + 1), size=n)
        dates = [start + pd.Timedelta(days=int(offset)) for offset in offsets]

        user_ids.extend([user_idx + 1] * n)
        movie_ids.extend((chosen + 1).tolist())
        timestamps.extend(dates)
        ratings.extend(user_ratings.tolist())
        completions.extend(np.round(finish, 4).tolist())
        minutes.extend(np.round(finish * movies.iloc[chosen]["duration_min"].to_numpy(), 1).tolist())

    interactions = pd.DataFrame(
        {
            "user_id": user_ids,
            "movie_id": movie_ids,
            "timestamp": pd.to_datetime(timestamps),
            "rating": ratings,
            "completion_pct": completions,
            "minutes_watched": minutes,
            "device": rng.choice(DEVICES, size=len(user_ids), p=[0.55, 0.28, 0.09, 0.08]),
        }
    ).sort_values(["user_id", "timestamp"]).reset_index(drop=True)

    data = StreamFlixData(
        users=users,
        movies=movies,
        interactions=interactions,
        genres=list(GENRES),
        ground_truth={
            "user_genre_affinity": affinity,
            "user_quality_sensitivity": quality_sensitivity,
            "user_popularity_bias": popularity_bias,
            "movie_quality": movie_quality.astype(np.float32),
            "movie_popularity": movie_pop.astype(np.float32),
            "user_segment": segment_idx,
            "segment_names": segment_names,
        },
    )
    data.validate()
    return data


def relevance_score(
    data: StreamFlixData, user_ids: np.ndarray, movie_ids: np.ndarray
) -> np.ndarray:
    """Relevancia "verdadera" (0-1) segun los gustos latentes.

    Se usa solo en la simulacion A/B y en la validacion del EDA. En produccion
    esta funcion no existiria: es el equivalente a conocer el contrafactual.
    """
    gt = data.ground_truth
    movie_genres = np.zeros((len(data.movies), len(data.genres)), dtype=np.float32)
    index = {genre: i for i, genre in enumerate(data.genres)}
    for row, value in enumerate(data.movies["genres"]):
        for genre in value.split("|"):
            movie_genres[row, index[genre]] = 1.0
    movie_norm = movie_genres / np.maximum(movie_genres.sum(axis=1)[:, None], 1.0)
    match = movie_norm[movie_ids - 1] @ gt["user_genre_affinity"][user_ids - 1].T
    match = np.clip(np.diag(match), 0, 1)
    quality = gt["movie_quality"][movie_ids - 1]
    return np.clip(0.75 * (match - 0.10) / 0.70 + 0.25 * quality, 0.0, 1.0)
