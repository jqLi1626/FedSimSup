"""Optional torchvision and LEAF dataset adapters.

All loaders return the same ``ClientDataset`` contract used by the reference
simulator.  Downloaded files remain in the caller-provided data directory.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import numpy as np

from .data import build_clients, load_cifar10_clients
from .types import ClientDataset


def cifar10_clients(
    root: str | Path = "data",
    *,
    num_clients: int = 50,
    alpha: float = 0.1,
    seed: int = 7,
    download: bool = True,
) -> List[ClientDataset]:
    """Convenience wrapper for the paper's CIFAR-10 Dirichlet setting."""

    return load_cifar10_clients(
        root,
        num_clients=num_clients,
        strategy="dirichlet",
        alpha=alpha,
        seed=seed,
        download=download,
    )


def torchvision_clients(
    dataset: str,
    root: str | Path = "data",
    *,
    num_clients: int = 50,
    alpha: float = 0.1,
    shards_per_client: int = 2,
    seed: int = 7,
    download: bool = True,
) -> List[ClientDataset]:
    """Load CIFAR-10 or CIFAR-100 and apply a reproducible client split."""

    try:
        from torchvision.datasets import CIFAR10, CIFAR100
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("torchvision is required for CIFAR datasets") from exc
    normalized = dataset.lower().replace("-", "")
    dataset_cls = {"cifar10": CIFAR10, "cifar100": CIFAR100}.get(normalized)
    if dataset_cls is None:
        raise ValueError("dataset must be cifar10 or cifar100")
    train = dataset_cls(root=str(root), train=True, download=download)
    test = dataset_cls(root=str(root), train=False, download=download)
    return build_clients(
        np.asarray(train.data),
        np.asarray(train.targets),
        np.asarray(test.data),
        np.asarray(test.targets),
        num_clients=num_clients,
        num_classes=10 if normalized == "cifar10" else 100,
        strategy="dirichlet",
        alpha=alpha,
        shards_per_client=shards_per_client,
        min_train_samples=max(1, len(train.targets) // (num_clients * 20)),
        seed=seed,
    )


def femnist_clients(
    json_path: str | Path,
    *,
    max_clients: int | None = None,
    test_fraction: float = 0.2,
    seed: int = 7,
    num_classes: int = 62,
) -> List[ClientDataset]:
    """Read one LEAF/FEMNIST JSON shard without downloading private data.

    LEAF releases differ slightly in whether records are under ``user_data``
    or nested in a list of shards; both common forms are accepted.  Each user's
    records remain grouped together, preserving the natural FEMNIST client
    identity.
    """

    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be in (0, 1)")
    source = Path(json_path)
    with source.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    user_data = payload.get("user_data", payload)
    if isinstance(user_data, list):
        merged = {}
        for shard in user_data:
            merged.update(shard.get("user_data", shard))
        user_data = merged
    if not isinstance(user_data, dict):
        raise ValueError("FEMNIST JSON must contain a user_data mapping")
    rng = np.random.default_rng(seed)
    clients: List[ClientDataset] = []
    for user_id, records in user_data.items():
        if max_clients is not None and len(clients) >= max_clients:
            break
        x = np.asarray(records.get("x", []))
        y = np.asarray(records.get("y", []), dtype=np.int64)
        if len(x) != len(y) or len(y) < 2:
            continue
        order = rng.permutation(len(y))
        test_size = max(1, int(round(len(y) * test_fraction)))
        test_idx, train_idx = order[:test_size], order[test_size:]
        if len(train_idx) == 0:
            train_idx, test_idx = test_idx[:1], test_idx[1:]
        clients.append(ClientDataset(x[train_idx], y[train_idx], x[test_idx], y[test_idx], num_classes))
    if not clients:
        raise ValueError(f"no usable clients found in {source}")
    return clients


def imagefolder_clients(
    train_root: str | Path,
    test_root: str | Path,
    *,
    num_clients: int = 100,
    alpha: float = 0.1,
    image_size: int = 64,
    max_samples: int | None = None,
    seed: int = 7,
) -> List[ClientDataset]:
    """Load an ImageFolder pair (for example ILSVRC train/val).

    Images are resized before being materialized, which keeps a small smoke
    test manageable.  For full ImageNet runs, replace this adapter with a lazy
    dataset if host memory is limited.
    """

    try:
        from PIL import Image
        from torchvision.datasets import ImageFolder
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("ImageFolder loading requires pillow and torchvision") from exc
    train_dataset = ImageFolder(str(train_root))
    test_dataset = ImageFolder(str(test_root))
    if train_dataset.classes != test_dataset.classes:
        raise ValueError("train and test ImageFolder class directories differ")

    def materialize(dataset, limit: int | None):
        samples = dataset.samples if limit is None else dataset.samples[:limit]
        images, labels = [], []
        for filename, label in samples:
            with Image.open(filename) as image:
                images.append(np.asarray(image.convert("RGB").resize((image_size, image_size))))
            labels.append(label)
        if not images:
            raise ValueError("ImageFolder contains no images")
        return np.stack(images), np.asarray(labels, dtype=np.int64)

    train_x, train_y = materialize(train_dataset, max_samples)
    test_x, test_y = materialize(test_dataset, max_samples)
    return build_clients(
        train_x,
        train_y,
        test_x,
        test_y,
        num_clients=num_clients,
        num_classes=len(train_dataset.classes),
        strategy="dirichlet",
        alpha=alpha,
        min_train_samples=1,
        seed=seed,
    )


def load_named_clients(name: str, root: str | Path = "data", **kwargs) -> List[ClientDataset]:
    """Dispatch a supported optional dataset by name."""

    normalized = name.lower().replace("-", "")
    if normalized in {"cifar10", "cifar100"}:
        return torchvision_clients(normalized, root, **kwargs)
    if normalized == "femnist":
        json_path = kwargs.pop("json_path", Path(root) / "femnist" / "all_data.json")
        return femnist_clients(json_path, **kwargs)
    if normalized == "imagenet":
        train_root = kwargs.pop("train_root", Path(root) / "imagenet" / "train")
        test_root = kwargs.pop("test_root", Path(root) / "imagenet" / "val")
        return imagefolder_clients(train_root, test_root, **kwargs)
    raise ValueError("supported named datasets: cifar10, cifar100, femnist, imagenet")
