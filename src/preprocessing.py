"""Preprocessing utilities."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    "base_risk",
    "velocity_score",
    "device_reputation",
    "geo_consistency",
    "history_depth",
]


@dataclass
class SplitData:
    """Container for train/test data."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    train_clients: pd.Series
    test_clients: pd.Series
    train_cost: pd.Series
    test_cost: pd.Series
    scaler: StandardScaler


def make_train_test_split(df: pd.DataFrame, test_size: float = 0.25, seed: int = 42) -> SplitData:
    """Create a reproducible stratified train/test split."""
    X = df[FEATURE_COLUMNS]
    y = df["fraud"]
    clients = df["client_id"]
    cost = df["friction_cost"]

    X_train, X_test, y_train, y_test, c_train, c_test, cost_train, cost_test = train_test_split(
        X, y, clients, cost, test_size=test_size, random_state=seed, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=FEATURE_COLUMNS, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=FEATURE_COLUMNS, index=X_test.index)

    return SplitData(
        X_train=X_train_scaled,
        X_test=X_test_scaled,
        y_train=y_train,
        y_test=y_test,
        train_clients=c_train,
        test_clients=c_test,
        train_cost=cost_train,
        test_cost=cost_test,
        scaler=scaler,
    )
