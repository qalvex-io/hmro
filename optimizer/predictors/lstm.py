"""LSTM time series predictor using PyTorch."""

import logging

import numpy as np

from .base import BasePredictor

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn

    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False


class _LSTMModel(nn.Module):
    """LSTM network."""

    def __init__(self, hidden_size: int, num_layers: int):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class LSTMPredictor(BasePredictor):
    """LSTM for time series prediction."""

    def __init__(self, hidden_size: int = 32, num_layers: int = 1, epochs: int = 50):
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.epochs = epochs
        self._model = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train LSTM on data."""
        if not PYTORCH_AVAILABLE:
            logger.error("PyTorch not installed")
            return

        # Convert to tensors
        X_t = torch.FloatTensor(X).unsqueeze(-1)
        y_t = torch.FloatTensor(y).unsqueeze(-1)

        self._model = _LSTMModel(self.hidden_size, self.num_layers)
        optimizer = torch.optim.Adam(self._model.parameters(), lr=0.001)
        loss_fn = nn.MSELoss()

        self._model.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            pred = self._model(X_t)
            loss = loss_fn(pred, y_t)
            loss.backward()
            optimizer.step()

        self._model.eval()

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict values."""
        if self._model is None:
            return np.full(len(X), 50.0)

        X_t = torch.FloatTensor(X).unsqueeze(-1)
        with torch.no_grad():
            return self._model(X_t).numpy().flatten()
