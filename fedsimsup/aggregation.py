"""Server-side aggregation equations from FedSimSup.

The functions here are backend agnostic: a model can be represented by a
mapping of parameter names to NumPy arrays, making the equations easy to test
without installing a deep-learning framework.  The optional PyTorch backend
uses the same equations on cloned ``state_dict`` values.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypeVar

import numpy as np

from .types import ArrayState

StateT = TypeVar("StateT", bound=Mapping[str, np.ndarray])


def compute_lambda(participating_samples: float, client_samples: float, k: int) -> float:
    """Compute Eq. (9), the data-volume interpolation factor ``lambda_i^t``."""

    if participating_samples < 0 or client_samples <= 0:
        raise ValueError("sample counts must be non-negative and client_samples positive")
    if k < 1:
        raise ValueError("k must be positive")
    denominator = participating_samples + k * client_samples
    if denominator <= 0:
        return 0.0
    return float(participating_samples / denominator)


def compute_beta(round_index: int, total_rounds: int, c: float = 40.0, gamma: float = 3 / 7) -> float:
    """Compute Eq. (10)'s round-dependent decay factor.

    The notation in the paper is ``C T^gamma`` (``T`` is the total number of
    rounds): beta is one before that threshold and then decays quadratically.
    ``round_index`` is one-based, matching Algorithm 1.
    """

    if round_index < 1 or total_rounds < 1:
        raise ValueError("round_index and total_rounds must be positive")
    if c <= 0 or gamma <= 0:
        raise ValueError("c and gamma must be positive")
    threshold = c * (float(total_rounds) ** gamma)
    if round_index < threshold:
        return 1.0
    return float(min(1.0, (threshold / float(round_index)) ** 2))


def compute_alpha(
    round_index: int,
    total_rounds: int,
    participating_samples: float,
    client_samples: float,
    k: int,
    c: float = 40.0,
    gamma: float = 3 / 7,
) -> float:
    """Compute ``alpha_i^t = lambda_i^t * beta^t`` (Eq. 8)."""

    return compute_lambda(participating_samples, client_samples, k) * compute_beta(
        round_index, total_rounds, c, gamma
    )


def _validate_states(states: Sequence[Mapping[str, np.ndarray]]) -> tuple[str, ...]:
    if not states:
        raise ValueError("at least one state is required")
    keys = tuple(states[0].keys())
    if not keys:
        raise ValueError("states must contain at least one parameter")
    for state in states[1:]:
        if set(state.keys()) != set(keys):
            raise ValueError("all states must have identical parameter keys")
    return keys


def weighted_average(states: Sequence[Mapping[str, np.ndarray]], weights: Sequence[float]) -> ArrayState:
    """Return a weighted parameter average without mutating any input."""

    keys = _validate_states(states)
    values = np.asarray(weights, dtype=np.float64)
    if values.ndim != 1 or len(values) != len(states):
        raise ValueError("weights must have one value per state")
    if np.any(values < 0) or not np.isfinite(values).all() or values.sum() <= 0:
        raise ValueError("weights must be finite, non-negative, and sum to a positive value")
    normalized = values / values.sum()
    result: ArrayState = {}
    for key in keys:
        arrays = [np.asarray(state[key]) for state in states]
        shape = arrays[0].shape
        if any(array.shape != shape for array in arrays):
            raise ValueError(f"parameter {key!r} has inconsistent shapes")
        result[key] = np.tensordot(normalized, np.stack(arrays, axis=0), axes=(0, 0))
    return result


def similarity_weighted_average(
    states: Sequence[Mapping[str, np.ndarray]], similarities: Sequence[float]
) -> ArrayState:
    """Average peer states using similarity weights.

    When all similarities are zero (possible for missing label metadata), the
    method falls back to a uniform average instead of producing NaNs.
    """

    values = np.asarray(similarities, dtype=np.float64)
    if values.ndim != 1 or len(values) != len(states):
        raise ValueError("similarities must have one value per state")
    if np.any(values < 0) or not np.isfinite(values).all():
        raise ValueError("similarities must be finite and non-negative")
    if values.sum() <= 0:
        values = np.ones_like(values)
    return weighted_average(states, values)


def mix_with_similarity(
    current: Mapping[str, np.ndarray],
    peer_states: Sequence[Mapping[str, np.ndarray]],
    similarities: Sequence[float],
    alpha: float,
) -> ArrayState:
    """Apply Eq. (7) to one non-participating client's inter-learning model."""

    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    if not peer_states:
        return {key: np.array(value, copy=True) for key, value in current.items()}
    peer_average = similarity_weighted_average(peer_states, similarities)
    keys = _validate_states([current, peer_average])
    return {
        key: (1.0 - alpha) * np.asarray(current[key]) + alpha * np.asarray(peer_average[key]) for key in keys
    }
