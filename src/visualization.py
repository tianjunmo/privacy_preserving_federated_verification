"""Visualization helpers."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_metric_comparison(metrics_df: pd.DataFrame, output_path: str | Path) -> None:
    """Save a bar chart comparing selected metrics by method."""
    selected = metrics_df[metrics_df["metric"].isin(["roc_auc", "average_precision", "fraud_capture_rate", "total_policy_cost"])]
    pivot = selected.pivot(index="metric", columns="method", values="value")
    ax = pivot.plot(kind="bar", figsize=(8, 5))
    ax.set_title("Centralized vs Federated Verification Modeling")
    ax.set_ylabel("Metric value")
    ax.set_xlabel("")
    ax.legend(loc="best")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_tradeoff(sweep_df: pd.DataFrame, output_path: str | Path) -> None:
    """Save verification threshold tradeoff plot."""
    plt.figure(figsize=(8, 5))
    for method, group in sweep_df.groupby("method"):
        plt.plot(group["threshold"], group["fraud_capture_rate"], marker="o", label=f"{method}: fraud capture")
        plt.plot(group["threshold"], group["false_friction_rate"], marker="x", linestyle="--", label=f"{method}: false friction")
    plt.xlabel("Verification threshold")
    plt.ylabel("Rate")
    plt.title("Security-Friction Tradeoff")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
