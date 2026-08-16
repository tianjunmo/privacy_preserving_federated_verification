# Limitations

This repository is a research prototype and has several limitations.

## Synthetic data

The dataset is generated synthetically and does not represent any real user, company, public agency, or deployment.

## Simplified privacy mechanism

The optional noise added during federated training is a simplified privacy-preserving approximation. It does not implement formal differential privacy accounting.

## Limited threat model

The prototype focuses on registration-risk prediction. It does not model the full lifecycle of account security, identity proofing, account recovery, abuse operations, or adversarial adaptation.

## No production claims

The repository does not claim production readiness, real-world adoption, legal compliance, or guaranteed security outcomes.

## Future work

Recommended extensions include:

- formal differential privacy accounting;
- secure aggregation simulation;
- fairness and accessibility metrics;
- non-IID stress testing;
- adversarial drift simulation;
- online learning under changing fraud patterns.
