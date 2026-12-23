"""Small data containers used by both backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np

ArrayState = Dict[str, np.ndarray]


@dataclass
class ClientDataset:
    """Train/test split and metadata for one federated client."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    num_classes: int

    def __post_init__(self) -> None:
        self.x_train = np.asarray(self.x_train)
        self.y_train = np.asarray(self.y_train, dtype=np.int64)
        self.x_test = np.asarray(self.x_test)
        self.y_test = np.asarray(self.y_test, dtype=np.int64)
        if len(self.x_train) != len(self.y_train):
            raise ValueError("x_train and y_train must have the same length")
        if len(self.x_test) != len(self.y_test):
            raise ValueError("x_test and y_test must have the same length")
        if self.num_classes < 2:
            raise ValueError("num_classes must be at least two")
        if len(self.y_train) == 0:
            raise ValueError("a client must have at least one training sample")
        if np.any(self.y_train < 0) or np.any(self.y_train >= self.num_classes):
            raise ValueError("training labels are outside [0, num_classes)")
        if len(self.y_test) and (np.any(self.y_test < 0) or np.any(self.y_test >= self.num_classes)):
            raise ValueError("test labels are outside [0, num_classes)")

    @property
    def num_samples(self) -> int:
        return int(self.y_train.size)

    @property
    def label_counts(self) -> np.ndarray:
        return np.bincount(self.y_train, minlength=self.num_classes).astype(np.float64)

    @property
    def label_proportions(self) -> np.ndarray:
        counts = self.label_counts
        return counts / counts.sum()


@dataclass
class RoundMetrics:
    """Metrics emitted after one communication round."""

    round: int
    participating_clients: List[int]
    mean_accuracy: float
    weighted_accuracy: float
    mean_loss: float
    alpha_mean: float
    beta: float

    def as_dict(self) -> Dict[str, Any]:
        return {
            "round": self.round,
            "participating_clients": list(self.participating_clients),
            "mean_accuracy": self.mean_accuracy,
            "weighted_accuracy": self.weighted_accuracy,
            "mean_loss": self.mean_loss,
            "alpha_mean": self.alpha_mean,
            "beta": self.beta,
        }
