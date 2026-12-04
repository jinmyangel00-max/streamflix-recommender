"""Utilidades de reporte."""

from streamflix.reporting.figures import image_to_base64, save_figure, setup_style
from streamflix.reporting.html_report import render_report

__all__ = ["setup_style", "save_figure", "image_to_base64", "render_report"]
