"""Pruebas de las funciones recursivas."""

from __future__ import annotations

from streamflix.ranking.recursive import (
    RecommendationNode,
    count_nodes,
    explain_recursive,
    flatten_recursive,
    prune_tree,
    top_k_recursive,
    tree_depth,
    tree_to_text,
)


def _tree() -> RecommendationNode:
    return RecommendationNode(
        label="Usuario 1",
        kind="usuario",
        score=1.0,
        children=[
            RecommendationNode(
                label="Accion",
                kind="genero",
                score=0.9,
                children=[
                    RecommendationNode(
                        label="2010s",
                        kind="decada",
                        score=0.8,
                        children=[
                            RecommendationNode("A", "pelicula", 0.7, movie_idx=10),
                            RecommendationNode("B", "pelicula", 0.6, movie_idx=20),
                        ],
                    )
                ],
            ),
            RecommendationNode(
                label="Drama",
                kind="genero",
                score=0.5,
                children=[
                    RecommendationNode(
                        label="1990s",
                        kind="decada",
                        score=0.4,
                        children=[RecommendationNode("C", "pelicula", 0.4, movie_idx=30)],
                    )
                ],
            ),
        ],
    )


def test_count_and_depth():
    tree = _tree()
    assert count_nodes(tree) == 8
    assert tree_depth(tree) == 4


def test_flatten_returns_leaves():
    leaves = flatten_recursive(_tree())
    assert {leaf.movie_idx for leaf in leaves} == {10, 20, 30}


def test_top_k_orders_and_deduplicates():
    tree = _tree()
    # Agrega un duplicado con menor score: debe conservarse el mayor.
    tree.children[1].children[0].children.append(
        RecommendationNode("A repetida", "pelicula", 0.1, movie_idx=10)
    )
    top = top_k_recursive(tree, 2)
    assert [leaf.movie_idx for leaf in top] == [10, 20]


def test_prune_removes_low_scores_and_empty_branches():
    pruned = prune_tree(_tree(), min_score=0.5)
    assert pruned is not None
    leaves = flatten_recursive(pruned)
    assert {leaf.movie_idx for leaf in leaves} == {10, 20}
    assert tree_depth(pruned) == 4


def test_prune_depth_limit():
    # Con max_depth=2 se corta antes de las decadas: no quedan ramas utiles.
    assert prune_tree(_tree(), min_score=0.0, max_depth=2) is None
    # Con max_depth=3 las peliculas (nivel 3) se conservan.
    pruned = prune_tree(_tree(), min_score=0.0, max_depth=3)
    assert pruned is not None
    assert {leaf.movie_idx for leaf in flatten_recursive(pruned)} == {10, 20, 30}


def test_explain_path():
    path = explain_recursive(_tree(), 30)
    assert path is not None
    assert path[-1].endswith("C")
    assert "Drama" in path[1]
    assert explain_recursive(_tree(), 999) is None


def test_tree_to_text_contains_all_branches():
    text = tree_to_text(_tree())
    assert "Usuario 1" in text
    assert "Accion" in text
    assert "Drama" in text
