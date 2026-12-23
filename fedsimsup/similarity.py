"""Client-similarity utilities.

FedSimSup measures similarity from the *label proportions* held by each
client.  Raw examples never leave a client; only this compact metadata is
needed by the server to construct the similarity matrix.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


def label_distribution(labels: Iterable[int], num_classes: int) -> np.ndarray:
    """Return a normalized class histogram.

    Empty inputs are represented by an all-zero vector.  This makes the helper
    useful while constructing a split and lets the cosine routine handle the
    edge case explicitly.
    """

    if num_classes < 1:
        raise ValueError("num_classes must be positive")
    values = np.asarray(list(labels), dtype=np.int64)
    if values.size == 0:
        return np.zeros(num_classes, dtype=np.float64)
    if np.any(values < 0) or np.any(values >= num_classes):
        raise ValueError("labels are outside [0, num_classes)")
    counts = np.bincount(values, minlength=num_classes).astype(np.float64)
    return counts / counts.sum()


def cosine_similarity_matrix(distributions: Sequence[Iterable[float]]) -> np.ndarray:
    """Compute a symmetric cosine-similarity matrix in ``[0, 1]``.

    Label-proportion vectors are non-negative, so the similarities are
    naturally non-negative.  A zero vector has no observed labels; its
    similarity with every *different* client is defined as zero and its
    diagonal is one.
    """

    vectors = np.asarray([np.asarray(v, dtype=np.float64) for v in distributions])
    if vectors.ndim != 2 or vectors.shape[0] == 0:
        raise ValueError("distributions must be a non-empty, rectangular sequence")
    if np.any(vectors < 0) or not np.isfinite(vectors).all():
        raise ValueError("distributions must contain finite, non-negative values")
    norms = np.linalg.norm(vectors, axis=1)
    safe = np.divide(
        vectors,
        norms[:, None],
        out=np.zeros_like(vectors),
        where=norms[:, None] > 0,
    )
    similarities = np.clip(safe @ safe.T, 0.0, 1.0)
    np.fill_diagonal(similarities, 1.0)
    return similarities


def similarities_from_labels(client_labels: Sequence[Iterable[int]], num_classes: int) -> np.ndarray:
    """Build a similarity matrix directly from per-client labels."""

    proportions = [label_distribution(labels, num_classes) for labels in client_labels]
    return cosine_similarity_matrix(proportions)
