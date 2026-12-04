"""Pruebas estadisticas para comparar modelos y sistemas."""

from __future__ import annotations

import numpy as np
from scipy import stats


def paired_bootstrap(
    differences: np.ndarray, n_samples: int = 2000, seed: int = 42
) -> dict:
    """IC 95% del uplift medio mediante bootstrap pareado.

    ``differences`` contiene la metrica del sistema nuevo menos la del sistema
    actual para cada usuario. Si el IC no incluye 0, la mejora es significativa
    al 5%.
    """
    differences = np.asarray(differences, dtype=float)
    differences = differences[np.isfinite(differences)]
    if len(differences) == 0:
        return {"media": 0.0, "ic_bajo": 0.0, "ic_alto": 0.0, "p_valor": 1.0, "n": 0}

    rng = np.random.default_rng(seed)
    means = np.empty(n_samples)
    for i in range(n_samples):
        sample = rng.choice(differences, size=len(differences), replace=True)
        means[i] = sample.mean()

    low, high = np.percentile(means, [2.5, 97.5])
    p_value = float((means <= 0).mean())
    p_value = min(1.0, 2 * min(p_value, 1 - p_value))
    return {
        "media": float(differences.mean()),
        "ic_bajo": float(low),
        "ic_alto": float(high),
        "p_valor": float(p_value),
        "n": int(len(differences)),
    }


def wilcoxon_test(differences: np.ndarray) -> dict:
    """Wilcoxon de rangos con signo como contraste no parametrico."""
    differences = np.asarray(differences, dtype=float)
    differences = differences[np.isfinite(differences) & (differences != 0)]
    if len(differences) < 10:
        return {"estadistico": float("nan"), "p_valor": float("nan"), "n": int(len(differences))}
    result = stats.wilcoxon(differences)
    return {
        "estadistico": float(result.statistic),
        "p_valor": float(result.pvalue),
        "n": int(len(differences)),
    }
