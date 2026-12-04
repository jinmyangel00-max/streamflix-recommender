"""Analisis exploratorio: patrones, correlaciones y recuperacion de segmentos."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

from streamflix.config import Config
from streamflix.data.schema import StreamFlixData
from streamflix.features.store import FeatureStore
from streamflix.reporting.figures import ACCENT, SECONDARY, save_figure, setup_style


def _gini(values: np.ndarray) -> float:
    values = np.sort(np.asarray(values, dtype=float))
    n = len(values)
    if n == 0 or values.sum() == 0:
        return 0.0
    index = np.arange(1, n + 1)
    return float((2 * (index * values).sum()) / (n * values.sum()) - (n + 1) / n)


def run_eda(
    data: StreamFlixData,
    store: FeatureStore,
    config: Config,
    figures_dir: str | Path,
) -> dict:
    setup_style()
    figures_dir = Path(figures_dir)
    figures: dict[str, str] = {}
    findings: dict = {}

    interactions = data.interactions.copy()
    movies = data.movies.copy()
    users = data.users.copy()

    # ------------------------------------------------------------ resumen general
    n_users = len(users)
    n_movies = len(movies)
    n_interactions = len(interactions)
    findings["resumen"] = {
        "usuarios": n_users,
        "peliculas": n_movies,
        "interacciones": n_interactions,
        "densidad_pct": 100 * n_interactions / (n_users * n_movies),
        "rating_medio": float(interactions["rating"].mean()),
        "rating_std": float(interactions["rating"].std(ddof=1)),
        "completion_media": float(interactions["completion_pct"].mean()),
        "minutos_medios": float(interactions["minutes_watched"].mean()),
        "fecha_inicio": str(interactions["timestamp"].min().date()),
        "fecha_fin": str(interactions["timestamp"].max().date()),
        "generos": len(data.genres),
    }

    # ------------------------------------------------ distribucion de ratings
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    counts = interactions["rating"].value_counts().sort_index()
    axes[0].bar(counts.index, counts.values, color=ACCENT)
    axes[0].set_title("Distribucion de calificaciones")
    axes[0].set_xlabel("Rating (1-5)")
    axes[0].set_ylabel("Interacciones")
    axes[0].grid(axis="y", alpha=0.4)
    axes[1].hist(interactions["completion_pct"], bins=30, color=SECONDARY, alpha=0.85)
    axes[1].set_title("Porcentaje de pelicula vista")
    axes[1].set_xlabel("Completion")
    axes[1].set_ylabel("Interacciones")
    axes[1].grid(axis="y", alpha=0.4)
    figures["ratings"] = save_figure(fig, figures_dir / "01_distribucion_ratings.png")

    # ---------------------------------------------------- rating medio por genero
    exploded = movies.assign(genero=movies["genres"].str.split("|")).explode("genero")
    merged = interactions.merge(exploded[["movie_id", "genero"]], on="movie_id")
    genre_stats = (
        merged.groupby("genero")["rating"].agg(["mean", "count"]).sort_values("mean", ascending=True)
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(genre_stats.index, genre_stats["mean"], color=ACCENT, alpha=0.9)
    ax.axvline(interactions["rating"].mean(), color=SECONDARY, linestyle="--", label="Media global")
    ax.set_xlim(1, 5)
    ax.set_xlabel("Rating medio")
    ax.set_title("Rating medio por genero (volumen en la etiqueta)")
    for row, (mean, count) in enumerate(zip(genre_stats["mean"], genre_stats["count"])):
        ax.text(mean + 0.02, row, f"n={count:,}", va="center", fontsize=8, color="#564D4D")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.4)
    figures["genres"] = save_figure(fig, figures_dir / "02_rating_por_genero.png")

    top_genre = genre_stats["mean"].idxmax()
    findings["genero_mejor_valorado"] = {
        "genero": str(top_genre),
        "rating_medio": float(genre_stats.loc[top_genre, "mean"]),
    }

    # ------------------------------------------------------------ correlaciones
    enriched = interactions.merge(
        movies[["movie_id", "year", "duration_min", "popularity", "quality"]], on="movie_id"
    )
    columns = {
        "rating": "rating",
        "completion_pct": "completion",
        "minutes_watched": "minutos",
        "year": "anio",
        "duration_min": "duracion",
        "popularity": "popularidad",
        "quality": "calidad",
    }
    corr = enriched[list(columns)].rename(columns=columns).corr()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    image = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)))
    ax.set_yticklabels(corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("Correlaciones en el comportamiento de consumo")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    figures["correlations"] = save_figure(fig, figures_dir / "03_correlaciones.png")

    findings["correlaciones"] = {
        "rating_completion": float(corr.loc["rating", "completion"]),
        "rating_minutos": float(corr.loc["rating", "minutos"]),
        "popularidad_rating": float(corr.loc["popularidad", "rating"]),
        "calidad_rating": float(corr.loc["calidad", "rating"]),
    }

    # ------------------------------------------- actividad de usuarios y Gini
    activity = interactions.groupby("user_id").size().sort_values(ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(np.arange(1, len(activity) + 1), activity.values, color=ACCENT)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_title("Cola larga de actividad por usuario")
    axes[0].set_xlabel("Usuarios (ordenados)")
    axes[0].set_ylabel("Interacciones")
    axes[0].grid(alpha=0.35)
    cumulative = np.cumsum(np.sort(activity.values)) / activity.sum()
    axes[1].plot(np.linspace(0, 1, len(cumulative)), cumulative, color=SECONDARY)
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="#8C8C8C")
    axes[1].set_title(f"Curva de Lorenz (Gini={_gini(activity.values):.2f})")
    axes[1].set_xlabel("Usuarios acumulados")
    axes[1].set_ylabel("Consumo acumulado")
    axes[1].grid(alpha=0.35)
    figures["activity"] = save_figure(fig, figures_dir / "04_actividad_usuarios.png")
    findings["concentracion"] = {
        "gini_actividad": _gini(activity.values),
        "top_10_pct_consumo": float(activity.head(max(1, len(activity) // 10)).sum() / activity.sum()),
    }

    # ------------------------------------------------ co-ocurrencia de generos
    cooccurrence = store.movie_features.genre_matrix.T @ store.movie_features.genre_matrix
    cooccurrence = cooccurrence / max(len(movies), 1)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    image = ax.imshow(cooccurrence, cmap="Reds")
    ax.set_xticks(range(len(data.genres)))
    ax.set_xticklabels(data.genres, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(data.genres)))
    ax.set_yticklabels(data.genres, fontsize=8)
    ax.set_title("Co-ocurrencia de generos en el catalogo")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    figures["cooccurrence"] = save_figure(fig, figures_dir / "05_coocurrencia_generos.png")

    # ------------------------------------------------------------- tendencia
    monthly = interactions.set_index("timestamp").resample("MS").agg(
        interacciones=("rating", "size"), rating=("rating", "mean")
    )
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(monthly.index, monthly["interacciones"], color=ACCENT, label="Interacciones")
    ax.set_ylabel("Interacciones", color=ACCENT)
    ax.tick_params(axis="y", labelcolor=ACCENT)
    ax2 = ax.twinx()
    ax2.plot(monthly.index, monthly["rating"], color=SECONDARY, label="Rating medio")
    ax2.set_ylabel("Rating medio", color=SECONDARY)
    ax2.tick_params(axis="y", labelcolor=SECONDARY)
    ax.set_title("Evolucion mensual del consumo y de la satisfaccion")
    ax.grid(alpha=0.3)
    figures["trend"] = save_figure(fig, figures_dir / "06_tendencia_mensual.png")

    # ------------------------------------- recuperacion de segmentos latentes
    observed = store.user_features.genre_affinity
    kmeans = KMeans(n_clusters=len(np.unique(data.ground_truth["user_segment"])), n_init=10, random_state=config.seed)
    clusters = kmeans.fit_predict(observed)
    ari = float(adjusted_rand_score(data.ground_truth["user_segment"], clusters))
    silhouette = float(silhouette_score(observed, clusters))
    findings["segmentos"] = {"ari": ari, "silhouette": silhouette, "n_clusters": len(np.unique(clusters))}

    contingency = pd.crosstab(
        pd.Series(clusters, name="cluster"), pd.Series(data.ground_truth["user_segment"], name="segmento")
    )
    contingency = contingency.div(contingency.sum(axis=0), axis=1)
    # Reordena clusters por segmento dominante para que el grafico sea legible.
    order = contingency.idxmax(axis=1).sort_values().index
    contingency = contingency.loc[order]
    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(contingency, cmap="Reds", aspect="auto")
    ax.set_xticks(range(contingency.shape[1]))
    ax.set_xticklabels([str(s + 1) for s in contingency.columns], fontsize=8)
    ax.set_yticks(range(contingency.shape[0]))
    ax.set_yticklabels([f"C{c}" for c in contingency.index], fontsize=8)
    ax.set_xlabel("Segmento latente real")
    ax.set_ylabel("Cluster descubierto")
    ax.set_title(f"Recuperacion de segmentos (ARI={ari:.2f}, silueta={silhouette:.2f})")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    figures["segments"] = save_figure(fig, figures_dir / "07_segmentos.png")

    return {
        "figures": figures,
        "findings": findings,
        "genre_stats": genre_stats.reset_index().to_dict(orient="records"),
    }
