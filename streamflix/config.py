"""Configuracion central del proyecto.

Los valores por defecto viven en un dataclass y pueden sobrescribirse con un
archivo YAML (ver ``configs/default.yaml``). Esto mantiene el pipeline
reproducible y facilita escalar el dataset sin tocar el codigo.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
EXTERNAL_DIR = DATA_DIR / "external"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


@dataclass
class Config:
    seed: int = 42

    n_users: int = 5000
    n_movies: int = 1200
    min_interactions: int = 30
    max_interactions: int = 100

    test_fraction: float = 0.2
    n_eval_users: int = 500
    n_recommendations: int = 10

    svd_components: int = 32
    knn_neighbors: int = 40
    tree_max_depth: int = 7
    tree_min_samples_leaf: int = 40
    tree_ccp_alpha: float = 0.0005
    candidate_pool: int = 150

    weight_content: float = 0.30
    weight_collaborative: float = 0.35
    weight_svd: float = 0.35
    tree_rerank_weight: float = 0.55

    ab_users: int = 400
    bootstrap_samples: int = 2000


def load_config(path: str | Path | None = None) -> Config:
    """Carga la configuracion por defecto y aplica las claves de un YAML."""
    config = Config()
    if path is None:
        return config

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No existe el archivo de configuracion: {path}")

    with path.open("r", encoding="utf-8") as handle:
        overrides = yaml.safe_load(handle) or {}

    valid = {field.name for field in fields(Config)}
    unknown = set(overrides) - valid
    if unknown:
        raise ValueError(f"Claves desconocidas en la configuracion: {sorted(unknown)}")

    for key, value in overrides.items():
        setattr(config, key, value)
    return config


def ensure_directories() -> None:
    """Crea los directorios de salida si no existen."""
    for directory in (SYNTHETIC_DIR, EXTERNAL_DIR, ARTIFACTS_DIR, REPORTS_DIR, FIGURES_DIR):
        directory.mkdir(parents=True, exist_ok=True)
