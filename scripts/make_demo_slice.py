"""Genera un corte de prueba de 100 películas para la app web.

El experimento completo (1.200 películas) se conserva en
``artifacts/site_data_full``. Este script toma ese catálogo y el motor
exportado, selecciona 100 películas que cubran los perfiles de ejemplo,
reconstruye sus valoraciones y descarga una fotografía de portada por
película en ``site/assets/posters``.

Uso::

    python scripts/make_demo_slice.py
    python scripts/make_demo_slice.py --movies 100 --no-posters

Las fotos son marcadores de posición de Picsum (Unsplash); los títulos del
catálogo son ficticios.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SITE_DATA = ROOT / "site" / "data"
SOURCE_DATA = ROOT / "artifacts" / "site_data_full"
INTERACTIONS_CSV = ROOT / "data" / "synthetic" / "interactions.csv"
POSTERS_DIR = ROOT / "site" / "assets" / "posters"

POSTER_WIDTH = 480
POSTER_HEIGHT = 720


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, separators=(",", ":"))


def select_movies(catalog: list[dict], engine: dict, interactions: pd.DataFrame, n_movies: int) -> list[int]:
    """Elige películas que cubran a las 13 personas y completa por popularidad."""
    known = {int(movie["id"]) for movie in catalog}
    selected: list[int] = []

    # Seis títulos por persona: garantiza que ninguna quede sin historial.
    for persona in engine["personas"]:
        user_id = int(persona["userId"])
        history = interactions[interactions["user_id"] == user_id].sort_values(
            ["rating", "timestamp"], ascending=[False, False]
        )
        taken = 0
        for movie_id in history["movie_id"].astype(int):
            if movie_id not in known or movie_id in selected:
                continue
            selected.append(movie_id)
            taken += 1
            if taken >= 6:
                break

    # Completar con las películas más vistas del dataset.
    counts = interactions.groupby("movie_id").size().to_dict()
    for movie_id, _ in sorted(counts.items(), key=lambda item: item[1], reverse=True):
        movie_id = int(movie_id)
        if movie_id in known and movie_id not in selected:
            selected.append(movie_id)
        if len(selected) >= n_movies:
            break

    return selected[:n_movies]


def rebuild_personas(catalog_by_id: dict[int, dict], engine: dict, interactions: pd.DataFrame, selected: list[int]) -> None:
    keep = set(selected)
    for persona in engine["personas"]:
        user_id = int(persona["userId"])
        history = interactions[
            (interactions["user_id"] == user_id) & (interactions["movie_id"].isin(keep))
        ].sort_values("timestamp", ascending=False)

        # El motor solo necesita un historial representativo, no las 100 filas.
        history = history.head(24)
        ratings = [
            {"movieId": int(row.movie_id), "rating": int(row.rating)}
            for row in history.itertuples()
        ]
        genre_counter: Counter[str] = Counter()
        for item in ratings:
            genre_counter.update(catalog_by_id[item["movieId"]]["genres"])

        persona["ratings"] = ratings
        persona["nRatings"] = len(ratings)
        persona["mean"] = (
            round(float(history["rating"].mean()), 3) if len(history) else 0.0
        )
        persona["topGenres"] = [genre for genre, _ in genre_counter.most_common(3)]


def choose_onboarding(catalog: list[dict], interactions: pd.DataFrame, selected: list[int], genres: list[str]) -> list[int]:
    """16 títulos variados por género y populares, para calibrar gustos."""
    counts = interactions[interactions["movie_id"].isin(set(selected))].groupby("movie_id").size().to_dict()

    def popularity(movie: dict) -> int:
        return int(counts.get(int(movie["id"]), 0))

    picked: list[int] = []
    for genre in genres:
        options = [
            movie
            for movie in catalog
            if genre in movie["genres"] and int(movie["id"]) not in picked
        ]
        if options:
            picked.append(int(max(options, key=popularity)["id"]))

    for movie in sorted(catalog, key=popularity, reverse=True):
        if len(picked) >= 16:
            break
        if int(movie["id"]) not in picked:
            picked.append(int(movie["id"]))

    return picked[:16]


def gradient_fallback(movie: dict, destination: Path) -> None:
    """Portada de respaldo si no hay red, para que ninguna tarjeta quede vacía."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return

    poster = movie.get("poster") or {}
    start = poster.get("c1", "#101018")
    end = poster.get("c2", "#3a0d12")
    image = Image.new("RGB", (POSTER_WIDTH, POSTER_HEIGHT), start)
    draw = ImageDraw.Draw(image)
    start_rgb = tuple(int(start[i : i + 2], 16) for i in (1, 3, 5))
    end_rgb = tuple(int(end[i : i + 2], 16) for i in (1, 3, 5))
    for y in range(POSTER_HEIGHT):
        ratio = y / max(1, POSTER_HEIGHT - 1)
        color = tuple(
            int(start_rgb[index] * (1 - ratio) + end_rgb[index] * ratio)
            for index in range(3)
        )
        draw.line([(0, y), (POSTER_WIDTH, y)], fill=color)
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, "JPEG", quality=82)


def fetch_poster(movie: dict) -> tuple[int, bool]:
    movie_id = int(movie["id"])
    destination = POSTERS_DIR / f"{movie_id}.jpg"
    if destination.exists() and destination.stat().st_size > 2000:
        return movie_id, True

    url = f"https://picsum.photos/seed/streamflix-{movie_id}/{POSTER_WIDTH}/{POSTER_HEIGHT}"
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for _ in range(3):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = response.read()
            if len(payload) > 2000:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(payload)
                return movie_id, True
        except Exception:
            continue

    gradient_fallback(movie, destination)
    return movie_id, destination.exists()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--movies", type=int, default=100)
    parser.add_argument("--source", type=Path, default=SOURCE_DATA)
    parser.add_argument("--no-posters", action="store_true")
    args = parser.parse_args()

    catalog_path = args.source / "catalog.json"
    engine_path = args.source / "engine.json"
    if not catalog_path.exists() or not engine_path.exists():
        raise SystemExit(
            f"No encuentro el catálogo completo en {args.source}. "
            "Copia ahí catalog.json y engine.json antes de ejecutar el corte."
        )
    if not INTERACTIONS_CSV.exists():
        raise SystemExit(f"No encuentro {INTERACTIONS_CSV}")

    catalog = load_json(catalog_path)
    engine = load_json(engine_path)
    interactions = pd.read_csv(
        INTERACTIONS_CSV,
        usecols=["user_id", "movie_id", "timestamp", "rating", "completion_pct"],
        parse_dates=["timestamp"],
    )

    selected = select_movies(catalog, engine, interactions, args.movies)
    catalog_by_id = {int(movie["id"]): movie for movie in catalog}
    kept_catalog = sorted(
        (catalog_by_id[movie_id] for movie_id in selected),
        key=lambda movie: int(movie["id"]),
    )
    kept_ids = {int(movie["id"]) for movie in kept_catalog}

    for movie in kept_catalog:
        movie["posterImage"] = f"assets/posters/{int(movie['id'])}.jpg"

    rebuild_personas(catalog_by_id, engine, interactions, selected)
    genres = [item["key"] for item in engine["dataset"]["genres"]]
    engine["onboarding"] = choose_onboarding(kept_catalog, interactions, selected, genres)

    sliced = interactions[interactions["movie_id"].isin(kept_ids)]
    users = int(sliced["user_id"].nunique())
    engine["dataset"]["users"] = users
    engine["dataset"]["movies"] = len(kept_catalog)
    engine["dataset"]["interactions"] = int(len(sliced))
    engine["dataset"]["density"] = round(
        len(sliced) / max(1, users * len(kept_catalog)) * 100, 2
    )
    engine["dataset"]["ratingMean"] = round(float(sliced["rating"].mean()), 3)
    engine["dataset"]["completionMean"] = round(
        float(sliced["completion_pct"].mean()), 3
    )
    engine["dataset"]["demoSlice"] = {
        "sourceMovies": len(catalog),
        "selectedMovies": len(kept_catalog),
        "note": "Corte de prueba de 100 películas; el experimento completo sigue en los informes.",
    }
    engine["generatedAt"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    save_json(SITE_DATA / "catalog.json", kept_catalog)
    save_json(SITE_DATA / "engine.json", engine)

    print(f"Catálogo: {len(kept_catalog)} películas")
    print(f"Usuarios con interacciones en el corte: {users}")
    print(f"Interacciones del corte: {len(sliced)}")
    print(f"Onboarding: {', '.join(str(item) for item in engine['onboarding'])}")
    missing = [
        persona["name"]
        for persona in engine["personas"]
        if len(persona["ratings"]) < 3
    ]
    if missing:
        print("AVISO, personas con menos de 3 valoraciones: " + ", ".join(missing))

    if args.no_posters:
        print("Fotos: omitidas por --no-posters")
        return 0

    POSTERS_DIR.mkdir(parents=True, exist_ok=True)
    results: list[bool] = []
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(fetch_poster, movie) for movie in kept_catalog]
        for future in as_completed(futures):
            movie_id, ok = future.result()
            results.append(ok)
            if not ok:
                print(f"Sin foto para {movie_id}")

    print(f"Fotos listas: {sum(results)}/{len(kept_catalog)} en {POSTERS_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
