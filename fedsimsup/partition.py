"""Reproducible Non-IID data partitioning helpers."""

from __future__ import annotations

from typing import List, Sequence

import numpy as np

from .types import ClientDataset


def _as_labels(labels: Sequence[int]) -> np.ndarray:
    values = np.asarray(labels, dtype=np.int64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("labels must be a non-empty one-dimensional array")
    if np.any(values < 0):
        raise ValueError("labels must be non-negative")
    return values


def dirichlet_partition(
    labels: Sequence[int],
    num_clients: int,
    alpha: float = 0.1,
    *,
    min_samples: int = 1,
    seed: int = 7,
    max_retries: int = 1_000,
) -> List[np.ndarray]:
    """Partition indices with a class-wise Dirichlet allocation.

    Every example is assigned exactly once.  Sampling independently for each
    class (rather than sampling a fixed-size client distribution) preserves
    the unequal client sizes described in the paper.  The split is retried if
    a client falls below ``min_samples``.
    """

    values = _as_labels(labels)
    if num_clients < 1:
        raise ValueError("num_clients must be positive")
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    if min_samples < 1:
        raise ValueError("min_samples must be positive")
    if values.size < num_clients * min_samples:
        raise ValueError("not enough examples for the requested minimum client size")
    rng = np.random.default_rng(seed)
    classes = np.unique(values)
    for _ in range(max_retries):
        buckets: List[List[int]] = [[] for _ in range(num_clients)]
        for cls in classes:
            cls_indices = np.flatnonzero(values == cls)
            rng.shuffle(cls_indices)
            proportions = rng.dirichlet(np.full(num_clients, alpha, dtype=np.float64))
            # Convert proportions to integer cut points while retaining every
            # index.  ``array_split`` avoids rounding loss.
            cuts = np.cumsum(proportions)[:-1] * len(cls_indices)
            chunks = np.split(cls_indices, cuts.astype(np.int64))
            for client_id, chunk in enumerate(chunks):
                buckets[client_id].extend(int(i) for i in chunk)
        _repair_minimum_sizes(buckets, min_samples, rng)
        sizes = np.asarray([len(bucket) for bucket in buckets])
        if np.all(sizes >= min_samples):
            result = [np.asarray(bucket, dtype=np.int64) for bucket in buckets]
            for bucket in result:
                rng.shuffle(bucket)
            return result
    raise RuntimeError(
        f"could not create a Dirichlet split with min_samples={min_samples} "
        f"after {max_retries} attempts; increase alpha or lower min_samples"
    )


def _repair_minimum_sizes(buckets: List[List[int]], min_samples: int, rng: np.random.Generator) -> None:
    """Move a few examples from large buckets to repair empty Dirichlet bins.

    Very concentrated Dirichlet draws can leave an empty client even when the
    total dataset is large enough.  The paper addresses this by repartitioning
    until a minimum is reached; moving only the deficit is equivalent for the
    practical purpose here and avoids an unbounded retry loop.
    """

    total = sum(len(bucket) for bucket in buckets)
    if total < len(buckets) * min_samples:
        return
    for recipient, bucket in enumerate(buckets):
        deficit = min_samples - len(bucket)
        while deficit > 0:
            donors = [
                index
                for index, candidate in enumerate(buckets)
                if index != recipient and len(candidate) > min_samples
            ]
            if not donors:
                return
            donor = max(donors, key=lambda index: len(buckets[index]))
            take = min(deficit, len(buckets[donor]) - min_samples)
            chosen = rng.choice(len(buckets[donor]), size=take, replace=False)
            chosen_set = set(int(value) for value in np.atleast_1d(chosen))
            moved = [value for index, value in enumerate(buckets[donor]) if index in chosen_set]
            buckets[donor] = [value for index, value in enumerate(buckets[donor]) if index not in chosen_set]
            bucket.extend(moved)
            deficit -= take


def pathological_partition(
    labels: Sequence[int],
    num_clients: int,
    shards_per_client: int = 2,
    *,
    seed: int = 7,
) -> List[np.ndarray]:
    """Create the classic label-sorted shard (pathological) split.

    Shards are sorted by label and randomly assigned to clients.  Any leftover
    shards are distributed round-robin, so no examples are silently dropped.
    """

    values = _as_labels(labels)
    if num_clients < 1 or shards_per_client < 1:
        raise ValueError("num_clients and shards_per_client must be positive")
    num_shards = num_clients * shards_per_client
    if len(values) < num_shards:
        raise ValueError("not enough examples for the requested number of shards")
    sorted_indices = np.argsort(values, kind="stable")
    shards = [chunk for chunk in np.array_split(sorted_indices, num_shards) if len(chunk)]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(shards))
    buckets: List[List[int]] = [[] for _ in range(num_clients)]
    for position, shard_id in enumerate(order):
        buckets[position % num_clients].extend(int(i) for i in shards[shard_id])
    result = [np.asarray(bucket, dtype=np.int64) for bucket in buckets]
    for bucket in result:
        rng.shuffle(bucket)
    return result


def make_synthetic_federated(
    *,
    num_clients: int = 12,
    num_classes: int = 4,
    samples_per_client: int = 160,
    test_samples_per_client: int = 80,
    feature_dim: int = 12,
    alpha: float = 0.25,
    noise: float = 0.65,
    seed: int = 7,
) -> List[ClientDataset]:
    """Generate a small, linearly separable heterogeneous benchmark.

    The generator is self-contained and requires no downloads, which makes it
    suitable for CI and for checking a new installation.  Each client's class
    prior is sampled from ``Dirichlet(alpha)`` and is used for both its train
    and test split.  Feature centers are shared globally, while class priors
    differ across clients just as in the paper's Dirichlet setting.
    """

    if num_clients < 1 or num_classes < 2 or feature_dim < 2:
        raise ValueError("num_clients >= 1, num_classes >= 2, feature_dim >= 2 required")
    if samples_per_client < 1 or test_samples_per_client < 1:
        raise ValueError("sample counts must be positive")
    if alpha <= 0 or noise <= 0:
        raise ValueError("alpha and noise must be positive")
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 2.0, size=(num_classes, feature_dim))
    # Spread centers farther apart in a deterministic way so the demo reaches
    # useful accuracy within a few dozen CPU rounds.
    centers += np.eye(num_classes, feature_dim) * 3.0
    clients: List[ClientDataset] = []
    for _ in range(num_clients):
        prior = rng.dirichlet(np.full(num_classes, alpha, dtype=np.float64))
        train_y = rng.choice(num_classes, size=samples_per_client, p=prior)
        test_y = rng.choice(num_classes, size=test_samples_per_client, p=prior)
        train_x = centers[train_y] + rng.normal(0.0, noise, size=(samples_per_client, feature_dim))
        test_x = centers[test_y] + rng.normal(0.0, noise, size=(test_samples_per_client, feature_dim))
        clients.append(
            ClientDataset(
                train_x.astype(np.float32),
                train_y,
                test_x.astype(np.float32),
                test_y,
                num_classes,
            )
        )
    return clients


def paired_partition(
    train_labels: Sequence[int],
    test_labels: Sequence[int],
    num_clients: int,
    *,
    alpha: float = 0.1,
    categories: int | None = None,
    min_train_samples: int = 10,
    seed: int = 7,
) -> tuple[List[np.ndarray], List[np.ndarray]]:
    """Allocate both official splits using the same client fractions within each class."""
    train, test = _as_labels(train_labels), _as_labels(test_labels)
    classes = np.unique(train)
    if not np.array_equal(classes, np.unique(test)):
        raise ValueError("paired splits require matching class sets")
    if num_clients < 1 or alpha <= 0 or min_train_samples < 1:
        raise ValueError("client count, alpha and minimum size must be positive")
    if len(train) < min_train_samples * num_clients or len(test) < num_clients:
        raise ValueError("too few samples for the requested clients")
    rng = np.random.default_rng(seed)
    groups = [
        (rng.permutation(np.flatnonzero(train == c)), rng.permutation(np.flatnonzero(test == c)))
        for c in classes
    ]
    if categories is not None:
        if not 1 <= categories <= len(classes) <= categories * num_clients:
            raise ValueError("infeasible category count")
        # Balanced class degrees. Swap edges while keeping each client's labels distinct.
        owners = np.zeros((len(classes), num_clients), dtype=bool)
        slots = np.arange(num_clients * categories)
        owners[rng.permutation(len(classes))[slots % len(classes)], slots // categories] = True
        for i, j in rng.integers(num_clients, size=(5 * len(slots), 2)):
            a = np.flatnonzero(owners[:, i] & ~owners[:, j])
            b = np.flatnonzero(owners[:, j] & ~owners[:, i])
            if len(a):
                x, y = rng.choice(a), rng.choice(b)
                owners[[x, y], i], owners[[x, y], j] = [False, True], [True, False]
    for _ in range(1000):
        sizes = np.zeros(num_clients, dtype=int)
        cuts = []
        for k, (tr, te) in enumerate(groups):
            if categories is None:
                weights = rng.dirichlet(np.full(num_clients, alpha)) * (sizes < len(train) / num_clients)
            else:
                weights = owners[k].astype(float)
            if weights.sum() == 0:
                break
            fractions = np.cumsum(weights / weights.sum())[:-1]
            left = np.rint(fractions * len(tr)).astype(int)
            right = np.rint(fractions * len(te)).astype(int)
            sizes += np.diff(np.r_[0, left, len(tr)])
            cuts.append((left, right))
        if len(cuts) != len(classes) or sizes.min() < min_train_samples:
            continue
        result = []
        for side in (0, 1):
            chunks = [np.split(g[side], c[side]) for g, c in zip(groups, cuts)]
            result.append([rng.permutation(np.concatenate(parts)) for parts in zip(*chunks)])
        if all(len(p) for p in result[1]):
            return result[0], result[1]
    raise ValueError("could not satisfy minimum client sizes with this partition")
