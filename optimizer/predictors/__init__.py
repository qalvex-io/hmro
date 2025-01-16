"""ML predictors for load forecasting."""

from .base import BasePredictor
from .linear import LinearPredictor

__all__ = ["BasePredictor", "LinearPredictor"]
