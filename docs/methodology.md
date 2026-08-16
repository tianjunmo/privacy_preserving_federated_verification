# Methodology

## Research framing

The prototype studies adaptive verification as a privacy-sensitive risk modeling problem. Multiple local institutions may observe registration events, but pooling raw logs can be undesirable because user-level behavioral and device signals may be sensitive.

The project therefore compares:

1. a centralized baseline model;
2. a federated model that learns from local clients without directly pooling raw records.

## Synthetic data

The generator creates synthetic registration events with:

- base risk score;
- activity velocity;
- device reputation;
- geographic consistency;
- account history depth;
- client identifier;
- binary fraud label;
- estimated verification friction cost.

The data are intentionally non-IID across clients to simulate different digital-service portals, regions, or operating units.

## Baseline method

The baseline is a centralized logistic regression model trained on pooled synthetic records.

This baseline is useful because it represents a simple and interpretable reference point for risk modeling when all training data are available in one location.

## Improved method

The improved method is a federated logistic regression model.

Each client:

1. receives the current global model parameters;
2. performs local gradient updates on local records;
3. sends updated parameters to the aggregator.

The aggregator computes a sample-size-weighted average of local parameters.

A small amount of Gaussian noise can be added to local updates to approximate privacy-preserving behavior. This is not a formal privacy guarantee, but it makes the tradeoff explicit and keeps the prototype lightweight.

## Evaluation

The experiment reports:

- ROC-AUC;
- average precision;
- F1 score;
- precision;
- recall;
- verification rate;
- fraud capture rate;
- false friction rate;
- verification cost;
- missed fraud cost;
- total policy cost.

The policy layer sends a registration event to enhanced verification when predicted risk exceeds a threshold.

## Reproducibility

The experiment fixes random seeds and writes both tabular metrics and figures to the `outputs/` directory.
