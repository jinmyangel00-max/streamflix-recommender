"""Exporta el catálogo y el motor del prototipo para la web interactiva.

Genera ``site/data/catalog.json`` y ``site/data/engine.json`` a partir del
bundle entrenado y del dataset sintético. El navegador usa estos artefactos
para construir el perfil del visitante, puntuar películas y explicar el
resultado con un árbol recursivo.

Uso::

    python scripts/export_web_data.py
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from streamflix.pipeline import load_bundle  # noqa: E402

SITE_DATA = ROOT / "site" / "data"
BUNDLE = ROOT / "artifacts" / "streamflix_bundle.joblib"
REPORTS = ROOT / "reports"

GENRE_LABELS = {
    "Accion": "Acción",
    "Aventura": "Aventura",
    "Animacion": "Animación",
    "Ciencia Ficcion": "Ciencia ficción",
    "Comedia": "Comedia",
    "Crimen": "Crimen",
    "Documental": "Documental",
    "Drama": "Drama",
    "Fantasia": "Fantasía",
    "Romance": "Romance",
    "Terror": "Terror",
    "Thriller": "Thriller",
}

GENRE_COLORS = {
    "Accion": ("#180607", "#7f1015", "#ff4d55"),
    "Aventura": ("#04140b", "#0f5132", "#3ddc84"),
    "Animacion": ("#0a1433", "#1d4ed8", "#67e8f9"),
    "Ciencia Ficcion": ("#050b1f", "#123a8a", "#38bdf8"),
    "Comedia": ("#1a1203", "#8a5a05", "#fbbf24"),
    "Crimen": ("#0b0d12", "#343a46", "#cbd5e1"),
    "Documental": ("#031514", "#0f4c4a", "#2dd4bf"),
    "Drama": ("#14100c", "#5b3a1e", "#e7b27a"),
    "Fantasia": ("#12051f", "#5b21b6", "#d8b4fe"),
    "Romance": ("#1b0710", "#9d174d", "#f9a8d4"),
    "Terror": ("#100303", "#5f0f0f", "#f87171"),
    "Thriller": ("#080c14", "#1e3a5f", "#93c5fd"),
}

GENRE_NOUNS = {
    "Accion": ["misión", "código", "impacto", "persecución", "fuego", "límite", "objetivo", "escape", "guerra", "acero", "trueno", "frontera", "rescate", "sombra", "asalto", "última hora"],
    "Aventura": ["mundo", "brújula", "selva", "tesoro", "isla", "montaña", "desierto", "mapa", "leyenda", "río", "horizonte", "templo", "expedición", "frontera", "oro", "camino"],
    "Animacion": ["reino", "papel", "luna", "monstruo", "fábrica", "sueño", "bosque", "estrella", "juguete", "magia", "nube", "dragón", "isla", "circo", "amigo", "aventura"],
    "Ciencia Ficcion": ["horizonte", "órbita", "nexo", "protocolo", "señal", "cosmos", "máquina", "futuro", "estrella", "código", "frontera", "memoria", "satélite", "portal", "titán", "espectro"],
    "Comedia": ["plan", "vecino", "boda", "desastre", "oficina", "familia", "viaje", "cita", "caos", "suegra", "pueblo", "empresa", "vacaciones", "mentira", "suerte", "reunión"],
    "Crimen": ["red", "archivo", "sombra", "cargo", "calle", "familia", "dinero", "policía", "juez", "testigo", "sangre", "ciudad", "mafia", "deuda", "verdad", "noche"],
    "Documental": ["planeta", "océano", "ciudad", "voces", "tierra", "memoria", "futuro", "frontera", "vida", "agua", "cielo", "pueblo", "archivo", "naturaleza", "guerra", "mente"],
    "Drama": ["invierno", "verano", "distancia", "silencio", "herida", "familia", "verdad", "adiós", "memoria", "casa", "tiempo", "perdón", "ceniza", "raíz", "orilla", "corazón"],
    "Fantasia": ["bosque", "reino", "corona", "magia", "dragón", "profecía", "cristal", "alba", "portal", "leyenda", "trono", "hechizo", "luna", "jardín", "espíritu", "reliquia"],
    "Romance": ["cartas", "invierno", "verano", "boda", "destino", "corazón", "distancia", "reencuentro", "promesa", "luna", "café", "azar", "memoria", "beso", "siempre", "adiós"],
    "Terror": ["casa", "susurro", "niebla", "sótano", "ritual", "sombra", "grito", "espejo", "pueblo", "noche", "puerta", "maldición", "silencio", "carne", "abismo", "cuervo"],
    "Thriller": ["testigo", "archivo", "habitación", "secreto", "pacto", "engaño", "juego", "noche", "error", "verdad", "silencio", "número", "puerta", "cámara", "sospecha", "deuda"],
}

ADJECTIVES = ["eterno", "oculto", "roto", "prohibido", "perdido", "silencioso", "ardiente", "infinito", "oscuro", "dorado", "salvaje", "olvidado", "imposible", "lejano", "secreto", "fugaz", "cruel", "perfecto"]

SECOND_NOUNS = ["sombras", "cenizas", "silencio", "fuego", "cristal", "tiempo", "memoria", "destino", "verdad", "noche", "alba", "océano", "cielo", "abismo", "invierno", "verano"]

SYNOPSIS = {
    "Accion": [
        "Una operación que salió mal deja a un equipo de élite sin apoyo y con {horas} horas para evitar una catástrofe.",
        "Cuando un mensaje cifrado pone en jaque a la ciudad, la única persona capaz de descifrarlo debe volver al servicio.",
        "Dos agentes rivales descubren que el enemigo real está dentro de la organización que juraron proteger.",
    ],
    "Aventura": [
        "Un mapa incompleto y una promesa antigua empujan a un grupo de desconocidos hacia un territorio que nadie ha logrado cruzar.",
        "La leyenda habla de una ciudad que aparece una vez cada cien años. Esta vez, alguien ha encontrado la entrada.",
        "Para recuperar lo que perdieron, tres viajeros deberán atravesar una selva que parece cambiar de forma.",
    ],
    "Animacion": [
        "En un mundo hecho de papel, una niña descubre que los dibujos de su cuaderno pueden cobrar vida... y equivocarse.",
        "Cuando la fábrica de sueños deja de funcionar, un grupo de inadaptados debe reparar la última máquina antes del amanecer.",
        "Un pequeño monstruo que le teme a la oscuridad se embarca en una aventura para devolverle la luz a su pueblo.",
    ],
    "Ciencia Ficcion": [
        "En un futuro donde las máquinas recuerdan por nosotros, una señal imposible obliga a revisar todo lo que creíamos saber.",
        "La última nave de exploración recibe una respuesta desde un planeta que, según los registros, nunca existió.",
        "Un experimento para predecir el futuro funciona demasiado bien: empieza a mostrar decisiones que aún no se han tomado.",
    ],
    "Comedia": [
        "Un plan perfecto, tres mentiras piadosas y una boda familiar que amenaza con convertirse en el desastre del año.",
        "Dos desconocidos descubren que comparten el mismo apartamento, el mismo perro y, aparentemente, la misma vida.",
        "Para conservar su empleo, un oficinista debe fingir que sabe hacer todo lo contrario de lo que sabe hacer.",
    ],
    "Crimen": [
        "Un expediente desaparecido conecta tres crímenes que la policía había cerrado demasiado rápido.",
        "El testigo más importante del caso tiene una memoria perfecta y una razón muy buena para mentir.",
        "En una ciudad donde todos deben favores, un detective descubre que la deuda más cara es la propia.",
    ],
    "Documental": [
        "Un recorrido por los territorios que el cambio climático está redibujando y por quienes se niegan a abandonarlos.",
        "Las voces de una comunidad que reconstruyó su memoria después de que el archivo oficial ardiera.",
        "Una mirada íntima a las personas que sostienen las ciudades invisibles de la economía moderna.",
    ],
    "Drama": [
        "Una familia se reúne después de años para vender la casa donde guardó todas sus versiones de la verdad.",
        "Un verano que parecía interminable se convierte en el punto exacto donde dos hermanos dejan de reconocerse.",
        "Cuando el pasado vuelve en forma de carta, alguien debe decidir si el perdón es una salida o una trampa.",
    ],
    "Fantasia": [
        "Un antiguo pacto se rompe y la última guardiana debe reunir las piezas de una corona que nadie quiere volver a ver.",
        "El bosque ha empezado a recordar. Y lo que recuerda no perdona.",
        "Para salvar a su hermana, un aprendiz de mago acepta un trato con la única criatura que nunca ha roto una promesa.",
    ],
    "Romance": [
        "Dos personas que se conocieron en el tren equivocado llevan años dejando cartas en el mismo buzón.",
        "Un reencuentro de verano obliga a dos antiguos amantes a decidir si lo suyo fue una historia o solo una costumbre.",
        "El azar los junta en la ciudad equivocada, con el tiempo justo para descubrir que no todo está perdido.",
    ],
    "Terror": [
        "La casa lleva décadas vacía, pero cada noche alguien enciende una luz en el séptimo piso.",
        "Un ritual para olvidar el pasado sale mal: ahora el pasado recuerda a todos los que participaron.",
        "En este pueblo nadie dice el nombre del bosque. Esta noche, alguien lo ha escrito en la puerta de la iglesia.",
    ],
    "Thriller": [
        "Un testigo protegido reconoce en las noticias a la persona que supuestamente lo había matado.",
        "La habitación 9 no aparece en los planos del hotel. Sin embargo, alguien acaba de reservarla.",
        "Un analista descubre un patrón en los expedientes cerrados: todos fueron firmados por la misma persona.",
    ],
}

NAMES = [
    ("Valentina", "VR", "#e11d48"),
    ("Mateo", "MG", "#0ea5e9"),
    ("Sofía", "SL", "#a855f7"),
    ("Diego", "DM", "#f97316"),
    ("Camila", "CT", "#14b8a6"),
    ("Lucas", "LR", "#eab308"),
    ("Elena", "EP", "#ec4899"),
    ("Javier", "JS", "#6366f1"),
    ("Nora", "NV", "#22c55e"),
    ("Andrés", "AG", "#f43f5e"),
    ("Lucía", "LF", "#06b6d4"),
    ("Tomás", "TB", "#8b5cf6"),
    ("Inés", "IR", "#f59e0b"),
]


def genre_label(key: str) -> str:
    return GENRE_LABELS.get(key, key)


def to_roman(number: int) -> str:
    values = [
        (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"),
    ]
    result = ""
    for value, symbol in values:
        while number >= value:
            result += symbol
            number -= value
    return result


TITLE_PATTERNS = [
    "{noun} de {noun2}",
    "{noun} y {noun2}",
    "El secreto de {noun2}",
    "La sombra de {noun2}",
    "Crónicas de {noun2}",
    "Más allá de {noun2}",
    "El precio de {noun2}",
    "La memoria de {noun2}",
    "{noun}: {noun2}",
    "El regreso de {noun2}",
]


def build_title_map(movies: pd.DataFrame) -> dict[int, str]:
    """Asigna un título único y gramatical a cada película.

    Se generan combinaciones por género, se descartan las que repiten una
    palabra y se asignan sin repetición global. Así no aparecen secuencias
    artificiales tipo ``IIIII``.
    """
    by_genre: dict[str, list[int]] = {}
    for row in movies.itertuples(index=False):
        genres = [g for g in str(row.genres).split("|") if g]
        primary = genres[0] if genres else "Drama"
        by_genre.setdefault(primary, []).append(int(row.movie_id))

    titles: dict[int, str] = {}
    used: set[str] = set()
    for genre, ids in by_genre.items():
        nouns = GENRE_NOUNS.get(genre, GENRE_NOUNS["Drama"])
        combos: list[str] = []
        for noun in nouns:
            for noun2 in SECOND_NOUNS:
                if noun.rstrip("s") == noun2.rstrip("s"):
                    continue
                for pattern in TITLE_PATTERNS:
                    title = pattern.format(noun=noun.title(), noun2=noun2)
                    words = re.findall(r"[a-záéíóúüñ]+", title.lower())
                    stems = [word.rstrip("s") for word in words]
                    if len(stems) != len(set(stems)):
                        continue
                    combos.append(title)
        combos = list(dict.fromkeys(combos))
        rng = random.Random(2_024 + len(titles))
        rng.shuffle(combos)
        queue = [title for title in combos if title.lower() not in used]
        for movie_id in ids:
            if not queue:
                base = f"Historia de {genre.lower()}"
                suffix = 2
                while f"{base} {to_roman(suffix)}".lower() in used:
                    suffix += 1
                title = f"{base} {to_roman(suffix)}"
            else:
                title = queue.pop()
            used.add(title.lower())
            titles[movie_id] = title
    return titles


def make_synopsis(title: str, genres: list[str], year: int, director: str, rng: random.Random) -> str:
    primary = genres[0] if genres else "Drama"
    options = SYNOPSIS.get(primary, SYNOPSIS["Drama"])
    text = rng.choice(options)
    text = text.replace("{horas}", str(rng.choice([12, 18, 24, 36, 48])))
    return f"{text} Una historia de {', '.join(genre_label(g).lower() for g in genres[:2])} dirigida por {director}."


def build_catalog(data, interactions: pd.DataFrame, svd) -> tuple[list[dict], list[int]]:
    movies = data.movies.copy().reset_index(drop=True)
    stats = (
        interactions.groupby("movie_id")
        .agg(rating_mean=("rating", "mean"), votes=("rating", "size"), completion=("completion_pct", "mean"))
        .reset_index()
    )
    movies = movies.merge(stats, on="movie_id", how="left")
    movies["rating_mean"] = movies["rating_mean"].fillna(3.29)
    movies["votes"] = movies["votes"].fillna(0).astype(int)
    movies["completion"] = movies["completion"].fillna(0.31)
    max_votes = max(1, int(movies["votes"].max()))
    movie_index = {int(mid): i for i, mid in enumerate(data.movies["movie_id"])}
    item_factors = svd.item_factors.T

    title_map = build_title_map(data.movies)
    catalog = []
    for row in movies.itertuples(index=False):
        genres = [g for g in str(row.genres).split("|") if g]
        rng = random.Random(31_337 + int(row.movie_id) * 97)
        title = title_map[int(row.movie_id)]
        synopsis = make_synopsis(title, genres, int(row.year), str(row.director), rng)
        primary = genres[0] if genres else "Drama"
        c1, c2, accent = GENRE_COLORS.get(primary, GENRE_COLORS["Drama"])
        idx = movie_index[int(row.movie_id)]
        factors = [round(float(v), 5) for v in item_factors[idx]]
        catalog.append(
            {
                "id": int(row.movie_id),
                "title": title,
                "originalTitle": f"Película {int(row.movie_id):04d}",
                "year": int(row.year),
                "genres": genres,
                "genreLabels": [genre_label(g) for g in genres],
                "duration": int(row.duration_min),
                "language": str(row.language),
                "maturity": str(row.maturity),
                "director": str(row.director),
                "cast": str(row.main_cast),
                "synopsis": synopsis,
                "rating": round(float(row.rating_mean), 3),
                "votes": int(row.votes),
                "popularity": round(float(row.votes) / max_votes, 4),
                "completion": round(float(row.completion), 3),
                "poster": {
                    "c1": c1,
                    "c2": c2,
                    "accent": accent,
                    "angle": int(rng.choice([115, 135, 155, 200, 225])),
                    "motif": int(rng.randrange(4)),
                },
                "svd": factors,
            }
        )

    # Set de calibración: una película popular y bien valorada por género,
    # más cuatro títulos transversales. Sirve para el onboarding.
    by_genre: dict[str, list[dict]] = {g: [] for g in data.genres}
    for movie in catalog:
        for g in movie["genres"]:
            by_genre[g].append(movie)
    onboarding: list[int] = []
    for g in data.genres:
        pool = [m for m in by_genre[g] if m["votes"] >= 40]
        if not pool:
            pool = by_genre[g]
        pool.sort(key=lambda m: (m["popularity"] * 0.55 + (m["rating"] / 5) * 0.45), reverse=True)
        # Rotamos para no elegir siempre el mismo título de cada género.
        if pool:
            onboarding.append(pool[min(2, len(pool) - 1)]["id"])
    onboarding = list(dict.fromkeys(onboarding))
    extras = sorted(catalog, key=lambda m: (m["popularity"] * 0.6 + m["rating"] / 5 * 0.4), reverse=True)
    for movie in extras:
        if len(onboarding) >= 16:
            break
        if movie["id"] not in onboarding:
            onboarding.append(movie["id"])

    return catalog, onboarding[:16]


def export_tree(models) -> dict:
    tree_model = models["Arbol de decision (CART)"].model
    tree = tree_model.tree_
    nodes = []
    for i in range(tree.node_count):
        value = tree.value[i][0]
        total = float(value.sum())
        nodes.append(
            {
                "f": int(tree.feature[i]),
                "t": round(float(tree.threshold[i]), 6),
                "l": int(tree.children_left[i]),
                "r": int(tree.children_right[i]),
                "p": round(float(value[1] / total) if total else 0.5, 6),
            }
        )
    return {
        "nodes": nodes,
        "nNodes": int(tree.node_count),
        "maxDepth": int(tree.max_depth),
        "features": [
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
        ],
        "importances": [round(float(v), 5) for v in tree_model.feature_importances_],
    }


def export_users(data, store, svd, personas: list[int]) -> list[dict]:
    factors = svd.user_factors
    means = svd.user_mean
    affinity = store.user_features.genre_affinity
    counts = store.user_features.rating_count
    top = np.argsort(-affinity, axis=1)
    selected: list[int] = []
    per_genre = 80
    for g in range(len(data.genres)):
        candidates = [u for u in np.argsort(-(top[:, 0] == g).astype(int) * counts) if top[u, 0] == g]
        selected.extend(candidates[:per_genre])
    selected = list(dict.fromkeys(selected + list(personas)))[:1000]

    users = []
    for u in selected:
        user_id = int(store.user_ids[u])
        top_genres = [data.genres[int(g)] for g in top[u, :3] if g >= 0 and affinity[u, int(g)] > 0]
        users.append(
            {
                "id": user_id,
                "mean": round(float(means[u]), 4),
                "n": int(counts[u]),
                "topGenres": top_genres,
                "factors": [round(float(v), 5) for v in factors[u]],
            }
        )
    return users


def export_personas(data, store, models, interactions: pd.DataFrame, catalog: list[dict]) -> list[dict]:
    movie_lookup = {m["id"]: m for m in catalog}
    affinity = store.user_features.genre_affinity
    counts = pd.Series(interactions.groupby("user_id").size())
    candidates = counts[counts >= 40].index
    top = np.argsort(-affinity, axis=1)
    chosen: list[int] = []
    for g in range(len(data.genres)):
        pool = [int(u) for u in candidates if top[store.user_index(int(u)), 0] == g]
        pool.sort(key=lambda u: int(counts[u]), reverse=True)
        if pool:
            chosen.append(pool[0])
    if 42 not in chosen:
        chosen.insert(0, 42)
    chosen = list(dict.fromkeys(chosen))[: len(NAMES)]

    personas = []
    for i, user_id in enumerate(chosen):
        name, initials, color = NAMES[i % len(NAMES)]
        user_idx = store.user_index(user_id)
        history = interactions[interactions["user_id"] == user_id].sort_values("timestamp")
        recent = history.tail(18)
        ratings = [
            {"movieId": int(row.movie_id), "rating": int(row.rating)}
            for row in recent.itertuples(index=False)
            if int(row.movie_id) in movie_lookup
        ]
        top_genres = [
            data.genres[int(g)]
            for g in top[user_idx, :3]
            if g >= 0 and affinity[user_idx, int(g)] > 0
        ]
        personas.append(
            {
                "id": f"u{user_id}",
                "userId": int(user_id),
                "name": name,
                "initials": initials,
                "color": color,
                "nRatings": int(counts[user_id]),
                "mean": round(float(store.user_features.mean_rating[user_idx]), 3),
                "topGenres": top_genres,
                "ratings": ratings,
            }
        )
    return personas


def main() -> None:
    SITE_DATA.mkdir(parents=True, exist_ok=True)
    print("Cargando bundle entrenado...")
    bundle = load_bundle(str(BUNDLE))
    data = bundle["data"]
    store = bundle["store"]
    models = bundle["models"]
    interactions = data.interactions

    svd = models["SVD (factores latentes)"]
    catalog, onboarding = build_catalog(data, interactions, svd)
    print(f"Catálogo: {len(catalog)} películas")

    personas = export_personas(data, store, models, interactions, catalog)
    print(f"Perfiles de ejemplo: {len(personas)}")

    users = export_users(data, store, svd, [p["userId"] for p in personas])
    print(f"Usuarios para vecinos: {len(users)}")

    tree = export_tree(models)
    metrics = json.loads((REPORTS / "metrics.json").read_text(encoding="utf-8"))
    eda = dict(metrics.get("eda", {}))
    # Las rutas de figuras son locales y no se usan en la app.
    eda.pop("figures", None)

    engine = {
        "generatedAt": "2026-12-03",
        "dataset": {
            "users": int(len(data.users)),
            "movies": int(len(data.movies)),
            "interactions": int(len(interactions)),
            "genres": [{"key": g, "label": genre_label(g)} for g in data.genres],
            "density": round(float(len(interactions)) / (len(data.users) * len(data.movies)) * 100, 2),
            "ratingMean": round(float(interactions["rating"].mean()), 3),
            "completionMean": round(float(interactions["completion_pct"].mean()), 3),
        },
        "model": {
            "name": "Híbrido (contenido + usuarios similares + SVD + árbol)",
            "weights": {"content": 0.30, "collaborative": 0.35, "svd": 0.35},
            "treeRerankWeight": 0.55,
            "neighbors": 40,
            "candidates": 150,
            "features": tree["features"],
            "importances": tree["importances"],
        },
        "tree": tree,
        "users": users,
        "personas": personas,
        "onboarding": onboarding,
        "evidence": {
            "models": metrics.get("models_table", []),
            "uplift": metrics.get("ranking_uplift", {}),
            "cvTree": metrics.get("cv_tree", {}),
            "cvRating": metrics.get("cv_rating", {}),
            "ab": metrics.get("ab", {}),
            "eda": eda,
            "tree": metrics.get("tree_info", {}),
        },
    }

    (SITE_DATA / "catalog.json").write_text(
        json.dumps(catalog, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    (SITE_DATA / "engine.json").write_text(
        json.dumps(engine, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )

    catalog_kb = (SITE_DATA / "catalog.json").stat().st_size / 1024
    engine_kb = (SITE_DATA / "engine.json").stat().st_size / 1024
    print(f"catalog.json: {catalog_kb:.0f} KB")
    print(f"engine.json: {engine_kb:.0f} KB")
    print(f"Onboarding: {len(onboarding)} películas")


if __name__ == "__main__":
    main()
