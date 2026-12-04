"""Pipeline reproducible de StreamFlix."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from streamflix.config import (
    ARTIFACTS_DIR,
    FIGURES_DIR,
    REPORTS_DIR,
    SYNTHETIC_DIR,
    Config,
    ensure_directories,
)
from streamflix.data.schema import StreamFlixData
from streamflix.data.splits import temporal_split
from streamflix.eda.analysis import run_eda
from streamflix.evaluation.cross_validation import (
    benchmark_inference,
    cross_validate_rating,
    cross_validate_tree,
)
from streamflix.evaluation.evaluator import evaluate_models
from streamflix.evaluation.statistical import paired_bootstrap, wilcoxon_test
from streamflix.features.store import build_feature_store
from streamflix.models.baseline import PopularityRecommender
from streamflix.models.collaborative import UserKNNRecommender
from streamflix.models.content_based import ContentBasedRecommender
from streamflix.models.decision_tree import DecisionTreeRecommender
from streamflix.models.hybrid import HybridRecommender
from streamflix.models.matrix_factorization import SVDRecommender
from streamflix.ranking.recursive import (
    build_recommendation_tree,
    count_nodes,
    prune_tree,
    top_k_recursive,
    tree_depth,
    tree_to_text,
)


def prepare_dataset(config: Config, dataset: str = "synthetic") -> StreamFlixData:
    if dataset == "synthetic":
        from streamflix.data.generator import generate_dataset

        data = generate_dataset(config)
        data.save(SYNTHETIC_DIR)
        return data
    if dataset == "movielens":
        from streamflix.data.loader import load_movielens

        return load_movielens(Path("data/external/ml-latest-small"))
    raise ValueError(f"Dataset desconocido: {dataset}")


def load_dataset(dataset: str = "synthetic") -> StreamFlixData:
    if dataset == "synthetic":
        return StreamFlixData.load(SYNTHETIC_DIR)
    if dataset == "movielens":
        from streamflix.data.loader import load_movielens

        return load_movielens(Path("data/external/ml-latest-small"))
    raise ValueError(f"Dataset desconocido: {dataset}")


def train_components(data: StreamFlixData, config: Config) -> dict[str, Any]:
    train, test = temporal_split(data.interactions, test_fraction=config.test_fraction)
    store = build_feature_store(data, train)
    timings: dict[str, float] = {}

    def fit(model):
        start = time.perf_counter()
        model.fit()
        timings[model.name] = time.perf_counter() - start
        return model

    baseline = fit(PopularityRecommender(config, store))
    content = fit(ContentBasedRecommender(config, store))
    collaborative = fit(UserKNNRecommender(config, store))
    svd = fit(SVDRecommender(config, store))
    tree = fit(DecisionTreeRecommender(config, store, base=content))
    hybrid = fit(HybridRecommender(config, store))

    models = {
        model.name: model
        for model in (baseline, content, collaborative, svd, tree, hybrid)
    }
    return {
        "data": data,
        "store": store,
        "train": train,
        "test": test,
        "models": models,
        "timings": timings,
    }


def save_bundle(components: dict[str, Any], config: Config) -> Path:
    path = ARTIFACTS_DIR / "streamflix_bundle.joblib"
    joblib.dump(
        {
            "config": config,
            "data": components["data"],
            "store": components["store"],
            "models": components["models"],
            "train": components["train"],
            "test": components["test"],
            "timings": components["timings"],
        },
        path,
        compress=3,
    )
    return path


def load_bundle(path: str | Path | None = None) -> dict[str, Any]:
    path = Path(path) if path else ARTIFACTS_DIR / "streamflix_bundle.joblib"
    if not path.exists():
        raise FileNotFoundError(
            f"No existe {path}. Ejecuta primero: python -m streamflix all"
        )
    return joblib.load(path)


def _jsonable(value: Any) -> Any:
    from dataclasses import asdict, is_dataclass

    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (pd.DataFrame, pd.Series)):
        return value.to_dict(orient="records")
    if isinstance(value, Path):
        return str(value)
    return value


def _model_figures(results: dict[str, Any], figures_dir: Path) -> dict[str, str]:
    import matplotlib.pyplot as plt

    from streamflix.reporting.figures import ACCENT, SECONDARY, save_figure, setup_style

    setup_style()
    figures: dict[str, str] = {}
    table = results["models_table"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ordered = table.sort_values("ndcg@10")
    axes[0].barh(ordered["modelo"], ordered["ndcg@10"], color=ACCENT)
    axes[0].set_title("NDCG@10 (mas alto es mejor)")
    axes[0].set_xlim(0, max(0.05, ordered["ndcg@10"].max() * 1.25))
    axes[0].grid(axis="x", alpha=0.35)
    axes[1].barh(ordered["modelo"], ordered["recall@10"], color=SECONDARY)
    axes[1].set_title("Recall@10 (mas alto es mejor)")
    axes[1].set_xlim(0, max(0.05, ordered["recall@10"].max() * 1.25))
    axes[1].grid(axis="x", alpha=0.35)
    figures["models"] = save_figure(fig, figures_dir / "08_comparacion_modelos.png")

    hybrid = results["components"]["models"]["Hibrido (contenido + colaborativo + arbol)"]
    tree_model = hybrid.tree.model
    from sklearn.tree import plot_tree

    from streamflix.features.store import PAIR_FEATURE_NAMES

    fig, ax = plt.subplots(figsize=(18, 8))
    plot_tree(
        tree_model,
        max_depth=3,
        feature_names=PAIR_FEATURE_NAMES,
        class_names=["No gusta", "Gusta"],
        filled=True,
        rounded=True,
        fontsize=7,
        ax=ax,
        impurity=False,
        proportion=True,
    )
    ax.set_title("Arbol de decision (primeros 3 niveles)")
    figures["tree"] = save_figure(fig, figures_dir / "09_arbol_decision.png")

    importances = results["tree_info"]["importance"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    names = list(importances.keys())
    values = list(importances.values())
    order = np.argsort(values)
    ax.barh(np.array(names)[order], np.array(values)[order], color=ACCENT)
    ax.set_title("Importancia de variables del arbol")
    ax.set_xlabel("Importancia relativa")
    ax.grid(axis="x", alpha=0.35)
    figures["importance"] = save_figure(fig, figures_dir / "10_importancia_variables.png")

    ab = results["ab"]["comparison"]
    labels = ["Satisfaccion (1-5)", "Minutos por sesion", "Finalizacion"]
    keys = ["satisfaccion", "minutos", "finalizacion"]
    actual = [ab[key]["actual_medio"] for key in keys]
    nuevo = [ab[key]["nuevo_medio"] for key in keys]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, label, old, new in zip(axes, labels, actual, nuevo):
        ax.bar(["Actual", "Nuevo"], [old, new], color=["#8C8C8C", ACCENT])
        ax.set_title(label)
        ax.grid(axis="y", alpha=0.35)
        for index, value in enumerate([old, new]):
            ax.text(index, value, f"{value:.2f}", ha="center", va="bottom", fontsize=9)
    figures["ab"] = save_figure(fig, figures_dir / "11_comparacion_ab.png")
    return figures


def run_full(config: Config, dataset: str = "synthetic", run_cv: bool = True) -> dict[str, Any]:
    ensure_directories()
    data = prepare_dataset(config, dataset)
    components = train_components(data, config)
    store = components["store"]
    models = components["models"]
    test = components["test"]

    evaluation = evaluate_models(models, data, store, test, config, k=config.n_recommendations)
    table = evaluation["table"]

    cv_tree = cross_validate_tree(data, config) if run_cv and data.ground_truth else None
    cv_rating = cross_validate_rating(data, config) if run_cv else None

    baseline_name = "Actual (popularidad + genero)"
    hybrid_name = "Hibrido (contenido + colaborativo + arbol)"
    differences = (
        evaluation["per_user"][hybrid_name]["ndcg@10"]
        - evaluation["per_user"][baseline_name]["ndcg@10"]
    )
    ranking_uplift = {
        "metric": "NDCG@10",
        "bootstrap": paired_bootstrap(
            differences, n_samples=config.bootstrap_samples, seed=config.seed
        ),
        "wilcoxon": wilcoxon_test(differences),
    }

    eda = run_eda(data, store, config, FIGURES_DIR)

    from streamflix.simulation.ab_test import run_ab_simulation

    ab = run_ab_simulation(data, store, models, config, k=config.n_recommendations)

    # Ejemplo de recomendaciones y arbol recursivo.
    example_user = int(evaluation["users"][0])
    example_rows = []
    for model_key in (baseline_name, hybrid_name):
        for rank, rec in enumerate(models[model_key].recommend(example_user, config.n_recommendations), start=1):
            example_rows.append(
                {
                    "sistema": model_key,
                    "movie_id": rec.movie_id,
                    "orden": rank,
                    "pelicula": rec.title,
                    "generos": rec.genres,
                    "anio": rec.year,
                    "score": round(rec.score, 4),
                    "explicacion": rec.explanation,
                }
            )
    example_frame = pd.DataFrame(example_rows)

    hybrid = models[hybrid_name]
    user_idx = store.user_index(example_user)
    scores = hybrid.score_users(np.array([user_idx], dtype=np.int32))[0]
    scores[store.seen_movies(user_idx)] = -np.inf
    tree = build_recommendation_tree(store, user_idx, scores, max_per_genre=4)
    tree = prune_tree(tree, min_score=float(np.min(scores[np.isfinite(scores)])), max_depth=3)
    # La explicacion debe referirse a una recomendacion del hibrido (la primera
    # fila del ejemplo puede pertenecer al sistema actual).
    hybrid_top = example_frame[example_frame["sistema"] == hybrid_name].iloc[0]
    recursive_example = {
        "user_id": example_user,
        "tree_text": tree_to_text(tree) if tree else "",
        "nodes": count_nodes(tree) if tree else 0,
        "depth": tree_depth(tree) if tree else 0,
        "top": [
            {
                "title": str(data.movies.iloc[leaf.movie_idx]["title"]),
                "score": round(leaf.score, 4),
            }
            for leaf in (top_k_recursive(tree, 5) if tree else [])
        ],
        "explanation": hybrid.explain(example_user, int(hybrid_top["movie_id"])) or [],
    }

    tree_info = {
        "training_rows": int(hybrid.tree.training_rows),
        "positive_rate": float(hybrid.tree.positive_rate),
        "max_depth_param": config.tree_max_depth,
        "learned_depth": int(hybrid.tree.model.get_depth()),
        "leaves": int(hybrid.tree.model.get_n_leaves()),
        "importance": hybrid.tree.feature_importances(),
    }

    benchmark_indices = np.array(
        [store.user_index(user_id) for user_id in evaluation["users"][:200]], dtype=np.int32
    )
    benchmarks = {
        name: benchmark_inference(model, benchmark_indices)
        for name, model in models.items()
    }

    results: dict[str, Any] = {
        "config": config,
        "dataset": dataset,
        "data_summary": eda["findings"]["resumen"],
        "split": {
            "train": int(len(components["train"])),
            "test": int(len(test)),
            "eval_users": int(evaluation["n_eval_users"]),
        },
        "timings": components["timings"],
        "benchmarks": benchmarks,
        "models_table": table,
        "rating_table": evaluation["rating_table"],
        "ranking_uplift": ranking_uplift,
        "cv_tree": cv_tree,
        "cv_rating": cv_rating,
        "eda": eda,
        "ab": ab,
        "tree_info": tree_info,
        "recursive_example": recursive_example,
        "example_recommendations": example_frame,
        "components": components,
        "evaluation": evaluation,
    }
    results["figures"] = _model_figures(results, FIGURES_DIR)

    # ------------------------------------------------------------------ guardado
    table.to_csv(REPORTS_DIR / "comparacion_modelos.csv", index=False, encoding="utf-8")
    evaluation["rating_table"].to_csv(REPORTS_DIR / "prediccion_ratings.csv", index=False, encoding="utf-8")
    ab["survey"].to_csv(REPORTS_DIR / "encuestas_simuladas.csv", index=False, encoding="utf-8")
    example_frame.to_csv(REPORTS_DIR / "ejemplo_recomendaciones.csv", index=False, encoding="utf-8")

    ab_rows = []
    for metric, values in ab["comparison"].items():
        ab_rows.append(
            {
                "metrica": metric,
                "actual": values["actual_medio"],
                "nuevo": values["nuevo_medio"],
                "uplift_pct": values["uplift_pct"],
                "ic_bajo": values["bootstrap"]["ic_bajo"],
                "ic_alto": values["bootstrap"]["ic_alto"],
                "p_valor": values["bootstrap"]["p_valor"],
            }
        )
    pd.DataFrame(ab_rows).to_csv(REPORTS_DIR / "comparacion_ab.csv", index=False, encoding="utf-8")

    if cv_tree:
        pd.DataFrame(cv_tree["folds"]).to_csv(REPORTS_DIR / "cv_arbol.csv", index=False, encoding="utf-8")
    if cv_rating:
        pd.DataFrame(cv_rating["folds"]).to_csv(REPORTS_DIR / "cv_svd.csv", index=False, encoding="utf-8")

    serializable = {
        key: _jsonable(value)
        for key, value in results.items()
        if key not in ("components", "evaluation")
    }
    serializable["eda"] = {
        "findings": _jsonable(eda["findings"]),
        "figures": _jsonable(eda["figures"]),
        "genre_stats": _jsonable(eda["genre_stats"]),
    }
    serializable["ab"] = {
        "n_usuarios": ab["n_usuarios"],
        "comparison": _jsonable(ab["comparison"]),
        "survey_summary": _jsonable(
            ab["survey"].groupby("sistema")[["csat_1_5", "nps_0_10", "sus_0_100"]].mean().reset_index()
        ),
    }
    (REPORTS_DIR / "metrics.json").write_text(
        json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    from streamflix.reporting.html_report import render_report

    report_path = render_report(results, REPORTS_DIR / "informe.html", FIGURES_DIR)
    results["report_path"] = str(report_path)

    save_bundle(components, config)
    return results
