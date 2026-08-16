"""Evaluation metrics for risk prediction and verification policy."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score


def classification_metrics(y_true, proba, threshold: float = 0.5) -> dict[str, float]:
    """Return standard binary classification metrics."""
    y_pred = (np.asarray(proba) >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "average_precision": float(average_precision_score(y_true, proba)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    }


def policy_metrics(y_true, proba, friction_cost, threshold: float = 0.5, fraud_loss: float = 1.0) -> dict[str, float]:
    """Evaluate adaptive verification policy from predicted risk."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    friction_cost = np.asarray(friction_cost)
    verify = (proba >= threshold).astype(int)

    fraud_caught = np.sum((verify == 1) & (y_true == 1))
    total_fraud = max(np.sum(y_true == 1), 1)
    false_friction = np.mean((verify == 1) & (y_true == 0))
    missed_fraud_cost = fraud_loss * np.mean((verify == 0) & (y_true == 1))
    verification_cost = float(np.mean(verify * friction_cost))
    total_policy_cost = missed_fraud_cost + verification_cost

    return {
        "verification_rate": float(np.mean(verify)),
        "fraud_capture_rate": float(fraud_caught / total_fraud),
        "false_friction_rate": float(false_friction),
        "verification_cost": float(verification_cost),
        "missed_fraud_cost": float(missed_fraud_cost),
        "total_policy_cost": float(total_policy_cost),
    }


def sweep_thresholds(y_true, proba, friction_cost) -> list[dict[str, float]]:
    """Evaluate policy metrics across thresholds."""
    rows = []
    for threshold in np.linspace(0.1, 0.9, 17):
        row = {"threshold": float(threshold)}
        row.update(policy_metrics(y_true, proba, friction_cost, threshold=threshold))
        rows.append(row)
    return rows
