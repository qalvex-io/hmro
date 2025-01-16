"""RandomForest predictor with caching."""

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from .base import BasePredictor


class RandomForestPredictor(BasePredictor):
    """RandomForest for non-linear patterns."""

    def __init__(self, n_estimators=50, random_state=42, use_cache=True):
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            random_state=random_state
        )
        self.use_cache = use_cache
        self._cache = {}

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(X, y)
        self._cache = {}

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.use_cache:
            cache_key = id(X)
            if cache_key in self._cache:
                return self._cache[cache_key]
            result = self.model.predict(X)
            self._cache[cache_key] = result
            return result
        return self.model.predict(X)
