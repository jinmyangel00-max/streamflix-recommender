"""Interfaz de linea de comandos de StreamFlix."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from streamflix.config import REPORTS_DIR, Config, load_config


def _console_utf8() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _config(args) -> Config:
    path = Path(args.config) if getattr(args, "config", None) else Path("configs/default.yaml")
    return load_config(path if path.exists() else None)


def _print_table(frame: pd.DataFrame) -> None:
    with pd.option_context("display.max_columns", 30, "display.width", 220):
        print(frame.to_string(index=False))


def cmd_all(args) -> None:
    from streamflix.pipeline import run_full

    results = run_full(_config(args), dataset=args.dataset, run_cv=not args.no_cv)
    table = results["models_table"].copy()
    print("\n=== Comparacion de modelos ===")
    _print_table(table[["modelo", "precision@5", "recall@10", "ndcg@10", "cobertura", "diversidad"]])
    print("\n=== Simulacion A/B ===")
    for metric, values in results["ab"]["comparison"].items():
        print(
            f"{metric:16s} actual={values['actual_medio']:.3f}  nuevo={values['nuevo_medio']:.3f}  "
            f"uplift={values['uplift_pct']:+.1f}%  IC95=[{values['bootstrap']['ic_bajo']:.3f}, "
            f"{values['bootstrap']['ic_alto']:.3f}]"
        )
    print(f"\nInforme: {results['report_path']}")
    print(f"Metricas: {REPORTS_DIR / 'metrics.json'}")


def cmd_generate(args) -> None:
    from streamflix.pipeline import prepare_dataset

    data = prepare_dataset(_config(args), dataset=args.dataset)
    print(
        f"Dataset generado: {len(data.users):,} usuarios, {len(data.movies):,} peliculas, "
        f"{len(data.interactions):,} interacciones"
    )
    print(f"Guardado en: data/{'synthetic' if args.dataset == 'synthetic' else 'external'}")


def cmd_recommend(args) -> None:
    from streamflix.pipeline import load_bundle

    bundle = load_bundle(args.bundle)
    store = bundle["store"]
    models = bundle["models"]
    data = bundle["data"]

    if args.user not in store.user_position:
        raise SystemExit(f"El usuario {args.user} no existe en el dataset")

    name = args.model or "Hibrido"
    matches = [key for key in models if name.lower() in key.lower()]
    if not matches:
        raise SystemExit(f"Modelo no encontrado. Opciones: {list(models)}")
    model = models[matches[0]]
    user_idx = store.user_index(args.user)
    history = data.interactions[data.interactions["user_id"] == args.user]
    favorite = np.argsort(-store.user_features.genre_affinity[user_idx])[:3]
    favorite_names = [data.genres[i] for i in favorite]

    print(f"\nUsuario {args.user} | {len(history)} peliculas vistas | generos afinidad: {', '.join(favorite_names)}")
    print(f"Modelo: {model.name}\n")
    for rank, rec in enumerate(model.recommend(args.user, args.k), start=1):
        print(f"{rank:2d}. {rec.title} ({rec.year}) [{rec.genres}] score={rec.score:.3f}")
        if rec.explanation:
            print(f"    explicacion: {rec.explanation}")
    print()


def cmd_evaluate(args) -> None:
    from streamflix.pipeline import load_dataset, prepare_dataset, train_components
    from streamflix.evaluation.evaluator import evaluate_models

    config = _config(args)
    try:
        data = load_dataset(args.dataset)
    except FileNotFoundError:
        data = prepare_dataset(config, args.dataset)
    components = train_components(data, config)
    evaluation = evaluate_models(
        components["models"], data, components["store"], components["test"], config
    )
    print("\n=== Evaluacion temporal (ranking) ===")
    _print_table(evaluation["table"])
    evaluation["table"].to_csv(REPORTS_DIR / "comparacion_modelos.csv", index=False, encoding="utf-8")
    print(f"\nGuardado en {REPORTS_DIR / 'comparacion_modelos.csv'}")


def cmd_simulate(args) -> None:
    from streamflix.pipeline import load_dataset, prepare_dataset, train_components
    from streamflix.simulation.ab_test import run_ab_simulation

    config = _config(args)
    try:
        data = load_dataset(args.dataset)
    except FileNotFoundError:
        data = prepare_dataset(config, args.dataset)
    components = train_components(data, config)
    ab = run_ab_simulation(data, components["store"], components["models"], config)
    print(f"\n=== Simulacion A/B con {ab['n_usuarios']} usuarios ===")
    for metric, values in ab["comparison"].items():
        print(
            f"{metric:16s} actual={values['actual_medio']:.3f}  nuevo={values['nuevo_medio']:.3f}  "
            f"uplift={values['uplift_pct']:+.1f}%  p={values['bootstrap']['p_valor']:.4f}"
        )


def cmd_eda(args) -> None:
    from streamflix.config import FIGURES_DIR, ensure_directories
    from streamflix.features.store import build_feature_store
    from streamflix.eda.analysis import run_eda
    from streamflix.pipeline import load_dataset, prepare_dataset
    from streamflix.data.splits import temporal_split

    ensure_directories()
    config = _config(args)
    try:
        data = load_dataset(args.dataset)
    except FileNotFoundError:
        data = prepare_dataset(config, args.dataset)
    train, _ = temporal_split(data.interactions, test_fraction=config.test_fraction)
    store = build_feature_store(data, train)
    eda = run_eda(data, store, config, FIGURES_DIR)
    print(f"Figuras generadas en {FIGURES_DIR}")
    for key, path in eda["figures"].items():
        print(f" - {key}: {path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="streamflix",
        description="Sistema de recomendacion personalizado para StreamFlix (prototipo).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--config", default="configs/default.yaml", help="Ruta del YAML de configuracion")
        p.add_argument("--dataset", choices=["synthetic", "movielens"], default="synthetic")

    p_all = sub.add_parser("all", help="Genera datos, entrena, evalua, simula y crea el informe")
    common(p_all)
    p_all.add_argument("--no-cv", action="store_true", help="Omite la validacion cruzada (mas rapido)")
    p_all.set_defaults(func=cmd_all)

    p_gen = sub.add_parser("generate", help="Genera el dataset sintetico")
    common(p_gen)
    p_gen.set_defaults(func=cmd_generate)

    p_rec = sub.add_parser("recommend", help="Recomienda peliculas a un usuario")
    p_rec.add_argument("--user", type=int, required=True)
    p_rec.add_argument("--k", type=int, default=10)
    p_rec.add_argument("--model", default="Hibrido", help="Nombre parcial del modelo")
    p_rec.add_argument("--bundle", default=None)
    p_rec.set_defaults(func=cmd_recommend)

    p_eval = sub.add_parser("evaluate", help="Entrena y evalua los modelos")
    common(p_eval)
    p_eval.set_defaults(func=cmd_evaluate)

    p_sim = sub.add_parser("simulate", help="Ejecuta la simulacion A/B")
    common(p_sim)
    p_sim.set_defaults(func=cmd_simulate)

    p_eda = sub.add_parser("eda", help="Genera el analisis exploratorio y las figuras")
    common(p_eda)
    p_eda.set_defaults(func=cmd_eda)

    return parser


def main(argv: list[str] | None = None) -> None:
    _console_utf8()
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
