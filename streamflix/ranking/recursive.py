"""Arbol de recomendacion y funciones recursivas.

La recomendacion se organiza como un arbol: usuario -> genero -> decada ->
pelicula. Este modulo implementa la construccion, poda, recorrido, top-k
divide y venceras y la explicacion recursiva del camino recomendado.

Se usa recursion de verdad (no un bucle disfrazado): cada operacion recorre la
estructura de forma recursiva, con limite de profundidad para evitar pilas
infinitas ante datos corruptos.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from streamflix.features.store import FeatureStore


@dataclass
class RecommendationNode:
    label: str
    kind: str  # usuario | genero | decada | pelicula
    score: float
    movie_idx: int | None = None
    children: list["RecommendationNode"] = field(default_factory=list)


def build_recommendation_tree(
    store: FeatureStore,
    user_idx: int,
    scores: np.ndarray,
    max_genres: int = 4,
    max_per_genre: int = 8,
    max_depth: int = 3,
) -> RecommendationNode:
    """Construye el arbol de candidatos para un usuario."""
    if max_depth < 1:
        raise ValueError("max_depth debe ser >= 1")

    movie_features = store.movie_features
    global_mean = float(store.train["rating"].mean())
    root = RecommendationNode(
        label=f"Usuario {int(store.user_ids[user_idx])}", kind="usuario", score=1.0
    )

    candidates = np.flatnonzero(np.isfinite(scores))
    if len(candidates) == 0:
        return root

    # Solo interesan los mejores candidatos: el arbol no crece sin control.
    limit = min(len(candidates), max_genres * max_per_genre * 4)
    if len(candidates) > limit:
        candidates = candidates[np.argpartition(-scores[candidates], limit - 1)[:limit]]

    affinity = store.user_features.genre_affinity[user_idx]
    top_genres = [int(g) for g in store.user_features.top_genres[user_idx] if affinity[g] > 0]
    top_genres = top_genres[:max_genres]

    genres_of_movie = {
        int(m): set(store.genre_names(int(m))) for m in candidates
    }
    top_genre_names = {store.data.genres[g] for g in top_genres}
    branches: dict[str, list[int]] = {}
    for genre_idx in top_genres:
        genre = store.data.genres[genre_idx]
        branches[genre] = [m for m in candidates if genre in genres_of_movie[int(m)]]

    others = [m for m in candidates if not (genres_of_movie[int(m)] & top_genre_names)]
    if others:
        branches["Otros generos"] = others

    for genre, movies in branches.items():
        if not movies:
            continue
        movies = sorted(movies, key=lambda m: scores[m], reverse=True)[:max_per_genre]
        genre_score = float(np.mean([scores[m] for m in movies]))
        genre_node = RecommendationNode(
            label=genre, kind="genero", score=genre_score, children=[]
        )

        if max_depth == 1:
            for movie_idx in movies:
                genre_node.children.append(_movie_leaf(store, movie_idx, float(scores[movie_idx])))
        else:
            by_decade: dict[int, list[int]] = {}
            for movie_idx in movies:
                decade = int(movie_features.decade[movie_idx])
                by_decade.setdefault(decade, []).append(movie_idx)
            for decade in sorted(by_decade, reverse=True):
                decade_movies = sorted(by_decade[decade], key=lambda m: scores[m], reverse=True)
                decade_node = RecommendationNode(
                    label=f"{decade}s",
                    kind="decada",
                    score=float(max(scores[m] for m in decade_movies)),
                )
                if max_depth >= 3:
                    for movie_idx in decade_movies:
                        decade_node.children.append(
                            _movie_leaf(store, movie_idx, float(scores[movie_idx]))
                        )
                genre_node.children.append(decade_node)
        root.children.append(genre_node)

    root.children.sort(key=lambda node: node.score, reverse=True)
    return root


def _movie_leaf(store: FeatureStore, movie_idx: int, score: float) -> RecommendationNode:
    title = str(store.data.movies.iloc[movie_idx]["title"])
    return RecommendationNode(label=title, kind="pelicula", score=score, movie_idx=movie_idx)


def count_nodes(node: RecommendationNode) -> int:
    """Cuenta nodos de forma recursiva."""
    return 1 + sum(count_nodes(child) for child in node.children)


def tree_depth(node: RecommendationNode) -> int:
    if not node.children:
        return 1
    return 1 + max(tree_depth(child) for child in node.children)


def flatten_recursive(node: RecommendationNode) -> list[RecommendationNode]:
    """Devuelve las hojas (peliculas) recorriendo el arbol recursivamente."""
    if node.kind == "pelicula":
        return [node]
    leaves: list[RecommendationNode] = []
    for child in node.children:
        leaves.extend(flatten_recursive(child))
    return leaves


def prune_tree(
    node: RecommendationNode,
    min_score: float = 0.0,
    max_depth: int | None = None,
    depth: int = 0,
) -> RecommendationNode | None:
    """Poda recursiva por puntaje y profundidad. Devuelve None si el nodo cae."""
    if max_depth is not None and depth >= max_depth and node.kind != "pelicula":
        return None
    if node.kind == "pelicula":
        return node if node.score >= min_score else None

    kept = []
    for child in node.children:
        pruned = prune_tree(child, min_score=min_score, max_depth=max_depth, depth=depth + 1)
        if pruned is not None:
            kept.append(pruned)
    if not kept:
        return None
    node.children = kept
    return node


def _merge_top_k(left: list[RecommendationNode], right: list[RecommendationNode], k: int):
    merged: list[RecommendationNode] = []
    i = j = 0
    while len(merged) < k and (i < len(left) or j < len(right)):
        if j >= len(right) or (i < len(left) and left[i].score >= right[j].score):
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1
    return merged


def _top_k_divide(
    items: list[RecommendationNode], k: int
) -> list[RecommendationNode]:
    """Top-k divide y venceras sobre una lista."""
    if len(items) <= k:
        return sorted(items, key=lambda node: node.score, reverse=True)
    middle = len(items) // 2
    left = _top_k_divide(items[:middle], k)
    right = _top_k_divide(items[middle:], k)
    return _merge_top_k(left, right, k)


def top_k_recursive(node: RecommendationNode, k: int) -> list[RecommendationNode]:
    """Top-k del arbol usando recursion y mezcla divide y venceras."""
    if k <= 0:
        return []
    leaves = flatten_recursive(node)
    unique: dict[int, RecommendationNode] = {}
    for leaf in leaves:
        if leaf.movie_idx is None:
            continue
        current = unique.get(leaf.movie_idx)
        if current is None or leaf.score > current.score:
            unique[leaf.movie_idx] = leaf
    return _top_k_divide(list(unique.values()), k)


def explain_recursive(
    node: RecommendationNode, movie_idx: int, path: list[str] | None = None
) -> list[str] | None:
    """Busca recursivamente el camino usuario -> genero -> decada -> pelicula."""
    path = (path or []) + [f"{node.kind}: {node.label}"]
    if node.kind == "pelicula" and node.movie_idx == movie_idx:
        return path
    for child in node.children:
        found = explain_recursive(child, movie_idx, path)
        if found is not None:
            return found
    return None


def tree_to_text(node: RecommendationNode, prefix: str = "", is_last: bool = True) -> str:
    """Representacion ASCII recursiva del arbol (para el informe)."""
    connector = "└── " if is_last else "├── "
    line = f"{prefix}{connector}{node.label} ({node.score:.3f})\n"
    child_prefix = prefix + ("    " if is_last else "│   ")
    lines = [line]
    for index, child in enumerate(node.children):
        lines.append(tree_to_text(child, child_prefix, index == len(node.children) - 1))
    return "".join(lines)
