"""Dataset preparation and client-split utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Literal, Sequence

import numpy as np

from .partition import make_synthetic_federated, paired_partition
from .types import ClientDataset

PartitionStrategy = Literal["dirichlet", "pathological"]


def build_clients(
    x_train: np.ndarray,
    y_train: Sequence[int],
    x_test: np.ndarray,
    y_test: Sequence[int],
    *,
    num_clients: int,
    num_classes: int,
    strategy: PartitionStrategy = "dirichlet",
    alpha: float = 0.1,
    shards_per_client: int = 2,
    min_train_samples: int = 1,
    seed: int = 7,
) -> List[ClientDataset]:
    """Turn centralized arrays into non-IID ``ClientDataset`` objects.

    Each class uses the same client allocation proportions in both splits.
    """

    x_train = np.asarray(x_train)
    y_train = np.asarray(y_train, dtype=np.int64)
    x_test = np.asarray(x_test)
    y_test = np.asarray(y_test, dtype=np.int64)
    if len(x_train) != len(y_train) or len(x_test) != len(y_test):
        raise ValueError("features and labels must have matching lengths")
    if num_clients < 1:
        raise ValueError("num_clients must be positive")

    if strategy not in ("dirichlet", "pathological"):
        raise ValueError(f"unknown partition strategy: {strategy}")
    train_parts, test_parts = paired_partition(
        y_train,
        y_test,
        num_clients,
        alpha=alpha,
        seed=seed,
        categories=shards_per_client if strategy == "pathological" else None,
        min_train_samples=min_train_samples,
    )
    return [
        ClientDataset(
            x_train[train_idx],
            y_train[train_idx],
            x_test[test_idx],
            y_test[test_idx],
            num_classes,
        )
        for train_idx, test_idx in zip(train_parts, test_parts)
    ]


def load_cifar10_clients(
    root: str | Path = "data",
    *,
    num_clients: int = 10,
    strategy: PartitionStrategy = "dirichlet",
    alpha: float = 0.1,
    shards_per_client: int = 2,
    seed: int = 7,
    download: bool = False,
) -> List[ClientDataset]:
    """Load CIFAR-10 through torchvision and create federated clients.

    This helper is optional and only imports torchvision when called.  Dataset
    files stay under ``root`` (ignored by Git) and are never included in a
    commit.
    """

    try:
        from torchvision.datasets import CIFAR10
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("CIFAR-10 loading requires torchvision; install requirements-torch.txt") from exc
    root = Path(root)
    train = CIFAR10(root=str(root), train=True, download=download)
    test = CIFAR10(root=str(root), train=False, download=download)
    return build_clients(
        np.asarray(train.data),
        np.asarray(train.targets),
        np.asarray(test.data),
        np.asarray(test.targets),
        num_clients=num_clients,
        num_classes=10,
        strategy=strategy,
        alpha=alpha,
        shards_per_client=shards_per_client,
        min_train_samples=max(1, len(train.targets) // (num_clients * 20)),
        seed=seed,
    )


def summarize_clients(clients: Sequence[ClientDataset]) -> List[Dict[str, Any]]:
    """Return JSON-friendly client statistics for reports and dashboards."""

    summary: List[Dict[str, Any]] = []
    for client_id, client in enumerate(clients):
        summary.append(
            {
                "client": client_id,
                "train_samples": client.num_samples,
                "test_samples": int(len(client.y_test)),
                "observed_classes": int(np.count_nonzero(client.label_counts)),
                "label_proportions": [round(float(value), 6) for value in client.label_proportions],
            }
        )
    return summary


__all__ = ["build_clients", "load_cifar10_clients", "make_synthetic_federated", "summarize_clients"]
