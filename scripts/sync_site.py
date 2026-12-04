"""Sincroniza el informe generado con el sitio web publicable.

Copia las figuras y el informe HTML autocontenido a ``site/`` y añade un
enlace flotante para volver a la propuesta. Se ejecuta después del pipeline::

    python scripts/sync_site.py

Es idempotente: puede ejecutarse tantas veces como haga falta.
"""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
SITE = ROOT / "site"
ASSETS = SITE / "assets"

BACK_LINK = """
<!-- enlace añadido por scripts/sync_site.py -->
<a id="volver-propuesta" href="index.html" style="position:fixed;right:18px;bottom:18px;z-index:9999;
   display:inline-flex;align-items:center;gap:8px;padding:10px 16px;border-radius:999px;
   background:#e50914;color:#fff;font:600 13px/1 -apple-system,'Segoe UI',Roboto,Arial,sans-serif;
   text-decoration:none;box-shadow:0 10px 28px rgba(0,0,0,.35)">&larr; Volver a la propuesta</a>
"""


def main() -> None:
    if not REPORTS.exists():
        raise SystemExit("No existe reports/. Ejecuta primero: python -m streamflix all")

    ASSETS.mkdir(parents=True, exist_ok=True)
    count = 0
    for figure in sorted((REPORTS / "figures").glob("*.png")):
        shutil.copy2(figure, ASSETS / figure.name)
        count += 1

    report = REPORTS / "informe.html"
    if not report.exists():
        raise SystemExit("No existe reports/informe.html")

    html = report.read_text(encoding="utf-8")
    if 'id="volver-propuesta"' not in html:
        html = html.replace("</body>", BACK_LINK + "</body>")

    (SITE / "informe.html").write_text(html, encoding="utf-8")

    # Métricas descargables para quien quiera auditar los resultados.
    metrics = REPORTS / "metrics.json"
    if metrics.exists():
        shutil.copy2(metrics, ASSETS / "metrics.json")

    print(f"Sitio sincronizado: {count} figuras + informe.html")


if __name__ == "__main__":
    main()
