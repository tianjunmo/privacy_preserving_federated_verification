# Privacy-Preserving Federated Verification

## Project overview

This repository is a lightweight research prototype for privacy-preserving adaptive verification in digital public-service onboarding.

The prototype simulates multiple agencies or service portals that each observe local registration-risk signals. Instead of pooling raw user-level data into one central system, the project trains a federated logistic model by aggregating model updates across local clients. It then evaluates whether the learned model can support adaptive verification decisions while reducing unnecessary friction.

This is intentionally a research prototype, not a production security system.

## Research problem

Digital public services increasingly rely on online registration, account recovery, and identity verification. A central technical challenge is to detect suspicious registration behavior while preserving privacy and keeping legitimate users from facing unnecessary verification steps.

The research question is:

> Can a lightweight federated learning approach approximate centralized risk modeling performance for adaptive verification decisions while avoiding raw data sharing?

## Why the topic matters

Secure and reliable access to digital services is important for public-sector systems, healthcare portals, education platforms, benefits systems, and civic infrastructure. Poor verification policies can create two different harms:

1. weak controls may allow automated abuse or fraudulent access;
2. overly strict controls may create unnecessary barriers for legitimate users.

A privacy-preserving verification model is useful because many public or semi-public institutions cannot freely pool sensitive registration logs, device attributes, or behavioral signals.

## Repository structure

```text
privacy_preserving_federated_verification/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    __init__.py
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py
  data/
  outputs/
```

## Installation

```bash
git clone <repo-url>
cd privacy_preserving_federated_verification
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Quick start

Run the reproducible experiment:

```bash
python experiments/run_experiment.py
```

Run tests:

```bash
pytest -q
```

## Methodology summary

The experiment compares two methods:

### Baseline method

A centralized logistic-regression model trained on pooled synthetic registration data. This represents the accuracy-oriented reference scenario where all data are pooled.

### Improved method

A federated logistic-regression model trained across simulated local clients. Each client performs local gradient updates and sends only parameter updates to a central aggregator. The experiment supports optional Gaussian noise on updates to approximate privacy-preserving training behavior.

## Example output

The experiment writes:

```text
outputs/metrics.json
outputs/metrics.csv
outputs/threshold_sweep.csv
outputs/model_comparison.png
outputs/friction_security_tradeoff.png
```

Example console output:

```text
Centralized baseline ROC-AUC: 0.89
Federated model ROC-AUC:     0.87
Centralized policy cost:     0.18
Federated policy cost:       0.19
```

Actual values may differ slightly depending on random seed and configuration.

## Limitations

- The dataset is synthetic and does not contain real user information.
- The privacy mechanism is simplified and is not a formal production-grade differential privacy guarantee.
- The threat model is limited to registration-risk prediction, not full account-security lifecycle management.
- The verification policy is evaluated offline in simulation.

## Future work

- Add formal differential privacy accounting.
- Support non-IID client distributions with stronger drift evaluation.
- Add fairness and accessibility metrics for verification friction.
- Evaluate robustness under adaptive adversarial behavior.
- Extend the model to online learning or contextual bandit policy optimization.

## Disclaimer

This repository is a research prototype. It is designed for reproducible experimentation and technical demonstration. It does not make claims of deployment, adoption, legal compliance, or guaranteed security performance.
