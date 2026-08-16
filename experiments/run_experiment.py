"""Run reproducible federated verification experiment."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import train_centralized_baseline
from src.data_generator import generate_registration_data
from src.evaluation import classification_metrics, policy_metrics, sweep_thresholds
from src.model import FederatedConfig, FederatedLogisticRegression
from src.preprocessing import make_train_test_split
from src.visualization import plot_metric_comparison, plot_tradeoff


def flatten_metrics(method: str, metrics: dict[str, float]) -> list[dict[str, float]]:
    return [{"method": method, "metric": k, "value": v} for k, v in metrics.items()]


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data"
    output_dir = project_root / "outputs"
    data_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)

    df = generate_registration_data(n_samples=8000, n_clients=6, seed=42)
    df.to_csv(data_dir / "synthetic_registration_events.csv", index=False)

    split = make_train_test_split(df, seed=42)

    baseline = train_centralized_baseline(split.X_train, split.y_train)
    baseline_proba = baseline.predict_proba(split.X_test)[:, 1]

    federated = FederatedLogisticRegression(
        n_features=split.X_train.shape[1],
        config=FederatedConfig(rounds=35, local_steps=8, learning_rate=0.08, l2=0.001, noise_std=0.01, seed=42),
    )
    federated.fit(split.X_train, split.y_train, split.train_clients)
    fed_proba = federated.predict_proba(split.X_test)[:, 1]

    baseline_results = {}
    baseline_results.update(classification_metrics(split.y_test, baseline_proba))
    baseline_results.update(policy_metrics(split.y_test, baseline_proba, split.test_cost))

    federated_results = {}
    federated_results.update(classification_metrics(split.y_test, fed_proba))
    federated_results.update(policy_metrics(split.y_test, fed_proba, split.test_cost))

    rows = []
    rows.extend(flatten_metrics("centralized_baseline", baseline_results))
    rows.extend(flatten_metrics("federated_privacy_preserving", federated_results))

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(output_dir / "metrics.csv", index=False)

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "centralized_baseline": baseline_results,
                "federated_privacy_preserving": federated_results,
                "federated_training_history": federated.history,
            },
            f,
            indent=2,
        )

    sweep_rows = []
    for row in sweep_thresholds(split.y_test, baseline_proba, split.test_cost):
        row["method"] = "centralized_baseline"
        sweep_rows.append(row)
    for row in sweep_thresholds(split.y_test, fed_proba, split.test_cost):
        row["method"] = "federated_privacy_preserving"
        sweep_rows.append(row)

    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(output_dir / "threshold_sweep.csv", index=False)

    plot_metric_comparison(metrics_df, output_dir / "model_comparison.png")
    plot_tradeoff(sweep_df, output_dir / "friction_security_tradeoff.png")

    print("Centralized baseline ROC-AUC:", round(baseline_results["roc_auc"], 4))
    print("Federated model ROC-AUC:    ", round(federated_results["roc_auc"], 4))
    print("Centralized policy cost:    ", round(baseline_results["total_policy_cost"], 4))
    print("Federated policy cost:      ", round(federated_results["total_policy_cost"], 4))
    print("Outputs written to:", output_dir)


if __name__ == "__main__":
    main()
