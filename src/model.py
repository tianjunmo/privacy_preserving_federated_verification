"""Federated logistic regression implemented with NumPy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class FederatedConfig:
    """Configuration for federated training."""

    rounds: int = 35
    local_steps: int = 8
    learning_rate: float = 0.08
    l2: float = 0.001
    noise_std: float = 0.01
    seed: int = 42


class FederatedLogisticRegression:
    """Simple federated logistic regression using parameter averaging.

    This is intentionally lightweight and transparent. It is not intended as a
    production federated-learning implementation.
    """

    def __init__(self, n_features: int, config: FederatedConfig | None = None):
        self.config = config or FederatedConfig()
        rng = np.random.default_rng(self.config.seed)
        self.weights = rng.normal(0, 0.01, size=n_features)
        self.bias = 0.0
        self.history: list[dict[str, float]] = []

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def _predict_raw(self, X: np.ndarray) -> np.ndarray:
        return X @ self.weights + self.bias

    def predict_proba(self, X) -> np.ndarray:
        """Return probabilities in scikit-learn compatible shape."""
        X_arr = np.asarray(X)
        p1 = self._sigmoid(self._predict_raw(X_arr))
        return np.column_stack([1 - p1, p1])

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series, client_ids: pd.Series) -> "FederatedLogisticRegression":
        """Train model using local client updates and weighted averaging."""
        rng = np.random.default_rng(self.config.seed)
        clients = sorted(pd.Series(client_ids).unique())

        X_np = np.asarray(X_train)
        y_np = np.asarray(y_train).astype(float)
        client_np = np.asarray(client_ids)

        for round_idx in range(self.config.rounds):
            local_weights = []
            local_biases = []
            local_sizes = []
            local_losses = []

            for client in clients:
                idx = np.where(client_np == client)[0]
                if len(idx) == 0:
                    continue

                X_local = X_np[idx]
                y_local = y_np[idx]
                w = self.weights.copy()
                b = float(self.bias)

                for _ in range(self.config.local_steps):
                    p = self._sigmoid(X_local @ w + b)
                    grad_w = (X_local.T @ (p - y_local)) / len(y_local) + self.config.l2 * w
                    grad_b = float(np.mean(p - y_local))
                    w -= self.config.learning_rate * grad_w
                    b -= self.config.learning_rate * grad_b

                if self.config.noise_std > 0:
                    w += rng.normal(0, self.config.noise_std, size=w.shape)
                    b += float(rng.normal(0, self.config.noise_std))

                pred = self._sigmoid(X_local @ w + b)
                loss = -np.mean(y_local * np.log(pred + 1e-9) + (1 - y_local) * np.log(1 - pred + 1e-9))

                local_weights.append(w)
                local_biases.append(b)
                local_sizes.append(len(idx))
                local_losses.append(loss)

            weights = np.asarray(local_sizes, dtype=float)
            weights = weights / weights.sum()

            self.weights = np.average(np.vstack(local_weights), axis=0, weights=weights)
            self.bias = float(np.average(np.asarray(local_biases), weights=weights))
            self.history.append({"round": round_idx + 1, "mean_local_loss": float(np.average(local_losses, weights=weights))})

        return self
