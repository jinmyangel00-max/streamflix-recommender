"""Ejecuta el pipeline completo de StreamFlix.

Uso:
    python scripts/run_all.py
    python scripts/run_all.py --no-cv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from streamflix.config import load_config
from streamflix.pipeline import run_full


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline completo de StreamFlix")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--dataset", choices=["synthetic", "movielens"], default="synthetic")
    parser.add_argument("--no-cv", action="store_true")
    args = parser.parse_args()

    config_path = Path(args.config)
    config = load_config(config_path if config_path.exists() else None)
    results = run_full(config, dataset=args.dataset, run_cv=not args.no_cv)
    print("Pipeline completado.")
    print(f"Informe: {results['report_path']}")
    print(results["models_table"].to_string(index=False))


if __name__ == "__main__":
    main()
