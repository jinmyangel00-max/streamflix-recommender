"""Capa de datos: generacion sintetica y carga de datasets externos."""

from streamflix.data.generator import GENRES, generate_dataset, relevance_score
from streamflix.data.loader import load_movielens
from streamflix.data.schema import StreamFlixData

__all__ = ["GENRES", "generate_dataset", "relevance_score", "load_movielens", "StreamFlixData"]
