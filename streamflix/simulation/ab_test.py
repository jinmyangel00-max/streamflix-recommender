"""Simulacion del impacto en satisfaccion y tiempo de visualizacion.

Los valores se generan a partir de la relevancia latente conocida del dataset
sintetico. Es un contrafactual: en un despliegue real estas columnas se
obtendrian de encuestas y del log de reproduccion.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from streamflix.evaluation.statistical import paired_bootstrap, wilcoxon_test


def _system_outcomes(
    recommended: list[list[int]],
    user_ids: list[int],
    data,
    store,
    k: int,
) -> dict[str, np.ndarray]:
    """Relevancia, satisfaccion, minutos y finalizacion por usuario."""
    durations = data.movies.set_index("movie_id")["duration_min"]
    flat_users: list[int] = []
    flat_movies: list[int] = []
    for user_id, movies in zip(user_ids, recommended):
        chosen = movies[:k]
        flat_users.extend([user_id] * len(chosen))
        flat_movies.extend(chosen)

    from streamflix.data.generator import relevance_score

    relevance = relevance_score(
        data, np.asarray(flat_users, dtype=np.int32), np.asarray(flat_movies, dtype=np.int32)
    )
    offset = 0
    satisfaction = []
    minutes = []
    completion = []
    expected_rating = []
    diversity = []

    for movies in recommended:
        chosen = movies[:k]
        if not chosen:
            satisfaction.append(1.0)
            minutes.append(0.0)
            completion.append(0.0)
            expected_rating.append(1.0)
            continue
        rel = relevance[offset : offset + len(chosen)]
        offset += len(chosen)

        genres = [store.genre_names(store.movie_index(mid)) for mid in chosen]
        pair_scores = []
        for i in range(len(genres)):
            for j in range(i + 1, len(genres)):
                a, b = set(genres[i]), set(genres[j])
                if a | b:
                    pair_scores.append(1.0 - len(a & b) / len(a | b))
        div = float(np.mean(pair_scores)) if pair_scores else 0.5

        duration = durations.reindex(chosen).to_numpy(dtype=float)
        finish = 0.10 + 0.80 * rel
        satisfaction.append(float(np.clip(1 + 4 * (0.8 * rel.mean() + 0.2 * div), 1, 5)))
        minutes.append(float(np.sum(duration * finish)))
        completion.append(float(finish.mean()))
        expected_rating.append(float(1 + 4 * rel.mean()))
        diversity.append(div)

    return {
        "satisfaccion": np.asarray(satisfaction),
        "minutos": np.asarray(minutes),
        "finalizacion": np.asarray(completion),
        "rating_esperado": np.asarray(expected_rating),
        "diversidad": np.asarray(diversity),
    }


def run_ab_simulation(
    data,
    store,
    models: dict,
    config,
    k: int = 10,
) -> dict:
    """Compara sistema actual vs hibrido con bootstrap pareado."""
    if not data.ground_truth:
        raise ValueError("La simulacion A/B requiere el dataset sintetico con ground_truth")

    rng = np.random.default_rng(config.seed)
    sample_size = min(config.ab_users, store.n_users)
    users = sorted(rng.choice(store.user_ids, size=sample_size, replace=False).tolist())

    baseline_name = "Actual (popularidad + genero)"
    new_name = "Hibrido (contenido + colaborativo + arbol)"
    if baseline_name not in models or new_name not in models:
        raise KeyError("Faltan el modelo base o el hibrido para la simulacion A/B")

    outcomes = {}
    recommendation_ids = {}
    for name in (baseline_name, new_name):
        lists = [[rec.movie_id for rec in models[name].recommend(uid, k)] for uid in users]
        recommendation_ids[name] = lists
        outcomes[name] = _system_outcomes(lists, users, data, store, k)

    comparison = {}
    for metric in ("satisfaccion", "minutos", "finalizacion", "rating_esperado"):
        baseline_values = outcomes[baseline_name][metric]
        new_values = outcomes[new_name][metric]
        differences = new_values - baseline_values
        comparison[metric] = {
            "actual_medio": float(baseline_values.mean()),
            "nuevo_medio": float(new_values.mean()),
            "uplift_absoluto": float(differences.mean()),
            "uplift_pct": float(100 * differences.mean() / baseline_values.mean())
            if baseline_values.mean() != 0
            else 0.0,
            "bootstrap": paired_bootstrap(
                differences, n_samples=config.bootstrap_samples, seed=config.seed
            ),
            "wilcoxon": wilcoxon_test(differences),
        }

    survey = simulate_survey(users, outcomes[baseline_name], outcomes[new_name], config)
    return {
        "n_usuarios": len(users),
        "comparison": comparison,
        "outcomes": outcomes,
        "recommendation_ids": recommendation_ids,
        "survey": survey,
    }


def simulate_survey(
    users: list[int], baseline: dict[str, np.ndarray], new: dict[str, np.ndarray], config
) -> pd.DataFrame:
    """Genera respuestas simuladas tipo Likert, CSAT, NPS y SUS."""
    rng = np.random.default_rng(config.seed + 1)
    rows = []
    for system, outcome in (("Sistema actual", baseline), ("Sistema nuevo", new)):
        for user_id, satisfaction in zip(users, outcome["satisfaccion"]):
            level = (satisfaction - 1) / 4
            easiness = int(np.clip(np.rint(1 + 4 * (level + rng.normal(0, 0.12))), 1, 5))
            rows.append(
                {
                    "user_id": user_id,
                    "sistema": system,
                    "p1_relevancia": easiness,
                    "p2_variedad": int(np.clip(np.rint(1 + 4 * (level + rng.normal(0, 0.15))), 1, 5)),
                    "p3_facilidad": int(np.clip(np.rint(1 + 4 * (level + rng.normal(0, 0.15))), 1, 5)),
                    "p4_intencion_uso": int(np.clip(np.rint(1 + 4 * (level + rng.normal(0, 0.14))), 1, 5)),
                    "p5_recomendaria": int(np.clip(np.rint(1 + 4 * (level + rng.normal(0, 0.14))), 1, 5)),
                    "csat_1_5": int(np.clip(np.rint(satisfaction + rng.normal(0, 0.25)), 1, 5)),
                    "nps_0_10": int(np.clip(np.rint(level * 10 + rng.normal(0, 0.8)), 0, 10)),
                    "sus_0_100": float(np.clip(level * 100 + rng.normal(0, 6), 0, 100)),
                }
            )
    return pd.DataFrame(rows)
