"""Evaluation, fairness, and history helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Sequence

import numpy as np

from .models import SoftmaxLinear
from .types import ClientDataset, RoundMetrics


@dataclass(frozen=True)
class ClientMetric:
    client: int
    loss: float
    accuracy: float
    samples: int


def evaluate_clients(
    model: SoftmaxLinear,
    inter_states: Sequence[Mapping[str, np.ndarray]],
    supervisor_states: Sequence[Mapping[str, np.ndarray]],
    clients: Sequence[ClientDataset],
) -> List[ClientMetric]:
    """Evaluate each personalized model and retain per-client detail."""

    if not (len(inter_states) == len(supervisor_states) == len(clients)):
        raise ValueError("one inter state and supervisor state are required per client")
    result: List[ClientMetric] = []
    for client_id, client in enumerate(clients):
        loss, accuracy = model.evaluate(
            inter_states[client_id], supervisor_states[client_id], client.x_test, client.y_test
        )
        result.append(ClientMetric(client_id, loss, accuracy, len(client.y_test)))
    return result


def summarize_metrics(metrics: Iterable[ClientMetric]) -> Dict[str, float]:
    """Aggregate client metrics, including simple fairness indicators."""

    rows = list(metrics)
    if not rows:
        raise ValueError("metrics cannot be empty")
    accuracies = np.asarray([row.accuracy for row in rows], dtype=np.float64)
    losses = np.asarray([row.loss for row in rows], dtype=np.float64)
    weights = np.asarray([row.samples for row in rows], dtype=np.float64)
    if np.any(weights <= 0):
        weights = np.ones_like(weights)
    return {
        "mean_loss": float(losses.mean()),
        "mean_accuracy": float(accuracies.mean()),
        "weighted_accuracy": float(np.average(accuracies, weights=weights)),
        "worst_client_accuracy": float(accuracies.min()),
        "accuracy_std": float(accuracies.std()),
        "accuracy_p10": float(np.percentile(accuracies, 10)),
    }


def history_rows(history: Sequence[RoundMetrics]) -> List[Dict[str, Any]]:
    """Convert dataclass history to stable JSON/CSV rows."""

    return [record.as_dict() for record in history]


def best_round(history: Sequence[RoundMetrics], metric: str = "weighted_accuracy") -> RoundMetrics:
    """Return the round with the highest requested metric."""

    if not history:
        raise ValueError("history cannot be empty")
    if metric not in {"mean_accuracy", "weighted_accuracy"}:
        raise ValueError("metric must be mean_accuracy or weighted_accuracy")
    return max(history, key=lambda record: getattr(record, metric))
