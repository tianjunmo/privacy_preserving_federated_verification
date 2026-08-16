"""Synthetic registration-risk data generator."""

from __future__ import annotations

import numpy as np
import pandas as pd


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid helper."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def generate_registration_data(
    n_samples: int = 8000,
    n_clients: int = 6,
    seed: int = 42,
    non_iid_strength: float = 0.45,
) -> pd.DataFrame:
    """Generate synthetic registration events across multiple local clients.

    Each client represents a separate service portal, agency, or operating unit.
    The feature distribution is intentionally non-IID to simulate realistic
    institutional differences.
    """
    rng = np.random.default_rng(seed)
    client_id = rng.integers(0, n_clients, size=n_samples)
    client_shift = rng.normal(0, non_iid_strength, size=(n_clients, 5))

    base_risk = rng.beta(2.0, 5.0, size=n_samples)
    velocity_score = rng.gamma(2.0, 1.0, size=n_samples)
    velocity_score = np.clip(velocity_score / np.percentile(velocity_score, 99), 0, 1)
    device_reputation = rng.beta(2.5, 3.5, size=n_samples)
    geo_consistency = rng.beta(5.0, 2.0, size=n_samples)
    history_depth = rng.exponential(1.0, size=n_samples)
    history_depth = np.clip(history_depth / np.percentile(history_depth, 99), 0, 1)

    X = np.column_stack([
        base_risk,
        velocity_score,
        device_reputation,
        geo_consistency,
        history_depth,
    ])
    shifted = X + client_shift[client_id] * np.array([0.12, 0.10, 0.08, 0.08, 0.06])
    shifted = np.clip(shifted, 0, 1)

    logit = (
        -2.2
        + 2.8 * shifted[:, 0]
        + 2.1 * shifted[:, 1]
        + 1.5 * shifted[:, 2]
        - 1.4 * shifted[:, 3]
        - 1.1 * shifted[:, 4]
        + 0.6 * (shifted[:, 1] > 0.75)
        + 0.5 * (shifted[:, 2] > 0.8)
    )
    fraud_probability = sigmoid(logit)
    fraud_label = rng.binomial(1, fraud_probability)

    friction_cost = 0.05 + 0.15 * (1 - shifted[:, 4]) + 0.10 * (1 - shifted[:, 3])
    friction_cost += rng.normal(0, 0.01, size=n_samples)
    friction_cost = np.clip(friction_cost, 0.02, 0.35)

    df = pd.DataFrame(
        shifted,
        columns=[
            "base_risk",
            "velocity_score",
            "device_reputation",
            "geo_consistency",
            "history_depth",
        ],
    )
    df["client_id"] = client_id
    df["fraud"] = fraud_label
    df["friction_cost"] = friction_cost
    return df
