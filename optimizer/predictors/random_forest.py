"""RandomForest predictor with caching."""

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from optimizer.config import DEFAULT_N_ESTIMATORS, DEFAULT_RANDOM_STATE

from .base import BasePredictor


class RandomForestPredictor(BasePredictor):
    """RandomForest for non-linear patterns."""

    def __init__(
        self,
        n_estimators=DEFAULT_N_ESTIMATORS,
        random_state=DEFAULT_RANDOM_STATE,
        use_cache=True
    ):
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            random_state=random_state
        )
        self.use_cache = use_cache
        self._cache = {}

    def _get_cache_key(self, X: np.ndarray) -> bytes:
        """Create cache key from array data."""
        return X.tobytes()

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(X, y)
        self._cache.clear()

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.use_cache:
            key = self._get_cache_key(X)
            if key in self._cache:
                return self._cache[key]
            result = self.model.predict(X)
            self._cache[key] = result
            return result
        return self.model.predict(X)
