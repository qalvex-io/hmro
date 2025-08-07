"""LSTM time series predictor using PyTorch."""

import logging

import numpy as np

from optimizer.config import (
    DEFAULT_RANDOM_STATE,
    LSTM_EPOCHS,
    LSTM_HIDDEN_SIZE,
    LSTM_LEARNING_RATE,
    LSTM_NUM_LAYERS,
    LSTM_PATIENCE,
)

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

    def __init__(
        self,
        hidden_size: int = LSTM_HIDDEN_SIZE,
        num_layers: int = LSTM_NUM_LAYERS,
        epochs: int = LSTM_EPOCHS,
        learning_rate: float = LSTM_LEARNING_RATE,
        patience: int = LSTM_PATIENCE,
        random_state: int | None = DEFAULT_RANDOM_STATE,
    ):
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.patience = patience
        self.random_state = random_state
        self._model = None
        self._min_val = 0.0
        self._max_val = 100.0
        self._last_sequence = None

    def _normalize(self, data: np.ndarray) -> np.ndarray:
        """Scale to 0-1 range."""
        if self._max_val == self._min_val:
            return np.zeros_like(data)
        return (data - self._min_val) / (self._max_val - self._min_val)

    def _denormalize(self, data: np.ndarray) -> np.ndarray:
        """Scale back to original range."""
        return data * (self._max_val - self._min_val) + self._min_val

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train LSTM on data."""
        if not PYTORCH_AVAILABLE:
            logger.error("PyTorch not installed")
            return

        if len(X) < 10:
            logger.warning("Not enough data for LSTM")
            return

        # Set seed for reproducibility
        if self.random_state is not None:
            torch.manual_seed(self.random_state)

        # Store normalization params
        all_data = np.concatenate([X.flatten(), y])
        self._min_val = float(np.min(all_data))
        self._max_val = float(np.max(all_data))

        # Normalize and convert to tensors
        X_norm = self._normalize(X)
        y_norm = self._normalize(y)
        X_t = torch.FloatTensor(X_norm).unsqueeze(-1)
        y_t = torch.FloatTensor(y_norm).unsqueeze(-1)

        self._model = _LSTMModel(self.hidden_size, self.num_layers)
        optimizer = torch.optim.Adam(self._model.parameters(), lr=self.learning_rate)
        loss_fn = nn.MSELoss()

        # Training with early stopping
        best_loss = float("inf")
        no_improve = 0

        self._model.train()
        for epoch in range(self.epochs):
            optimizer.zero_grad()
            pred = self._model(X_t)
            loss = loss_fn(pred, y_t)
            loss.backward()
            optimizer.step()

            if loss.item() < best_loss:
                best_loss = loss.item()
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    logger.debug(f"Early stopping at epoch {epoch}")
                    break

        self._model.eval()
        # Save last sequence for forecast
        self._last_sequence = X_norm[-1] if len(X.shape) > 1 else X_norm

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict values."""
        if self._model is None:
            return np.full(len(X), 50.0)

        X_norm = self._normalize(X)
        X_t = torch.FloatTensor(X_norm).unsqueeze(-1)
        with torch.no_grad():
            pred = self._model(X_t).numpy().flatten()
        return self._denormalize(pred)

    def forecast(self, steps: int = 1) -> np.ndarray:
        """Forecast multiple steps ahead using autoregression."""
        if self._model is None or self._last_sequence is None:
            return np.full(steps, 50.0)

        predictions = []
        seq = self._last_sequence.copy()

        with torch.no_grad():
            for _ in range(steps):
                x = torch.FloatTensor(seq).unsqueeze(0).unsqueeze(-1)
                pred = self._model(x).item()
                predictions.append(pred)
                # Shift and append prediction
                seq = np.roll(seq, -1)
                seq[-1] = pred

        return self._denormalize(np.array(predictions))
