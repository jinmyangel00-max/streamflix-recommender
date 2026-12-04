"""Modelos de recomendacion del prototipo StreamFlix."""

from streamflix.models.base import Recommendation, Recommender, minmax_rows
from streamflix.models.baseline import PopularityRecommender
from streamflix.models.collaborative import UserKNNRecommender
from streamflix.models.content_based import ContentBasedRecommender
from streamflix.models.decision_tree import DecisionTreeRecommender
from streamflix.models.hybrid import HybridRecommender
from streamflix.models.matrix_factorization import SVDRecommender

__all__ = [
    "Recommendation",
    "Recommender",
    "minmax_rows",
    "PopularityRecommender",
    "ContentBasedRecommender",
    "UserKNNRecommender",
    "SVDRecommender",
    "DecisionTreeRecommender",
    "HybridRecommender",
]
