"""Centralized baseline model."""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression


def train_centralized_baseline(X_train, y_train) -> LogisticRegression:
    """Train a centralized logistic-regression classifier."""
    model = LogisticRegression(max_iter=1000, solver="lbfgs")
    model.fit(X_train, y_train)
    return model
