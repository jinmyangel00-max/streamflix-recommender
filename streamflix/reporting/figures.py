"""Configuracion de graficos y utilidades de reporte."""

from __future__ import annotations

import base64
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = ["#E50914", "#221F1F", "#F5F5F1", "#B81D24", "#564D4D", "#8C8C8C", "#D9D9D9"]
ACCENT = "#E50914"
SECONDARY = "#221F1F"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#D9D9D9",
            "axes.labelcolor": "#221F1F",
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.color": "#564D4D",
            "ytick.color": "#564D4D",
            "text.color": "#221F1F",
            "font.family": "DejaVu Sans",
            "grid.color": "#E8E8E8",
            "figure.dpi": 110,
            "savefig.dpi": 130,
            "savefig.bbox": "tight",
        }
    )


def save_figure(fig, path: str | Path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def image_to_base64(path: str | Path) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


def format_number(value: float, decimals: int = 2) -> str:
    return f"{value:,.{decimals}f}".replace(",", ".")
