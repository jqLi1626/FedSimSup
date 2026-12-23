"""Explicit public payloads for the simulated client/server boundary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .models import clone_state
from .types import ArrayState


@dataclass(frozen=True)
class ClientUpdate:
    """What a client is allowed to upload after local training.

    ``supervisor_state`` is intentionally not a field: the type makes it hard
    to accidentally serialize private supervisor parameters in an experiment
    runner.
    """

    client_id: int
    inter_state: Mapping[str, np.ndarray]
    sample_count: int

    def public_state(self) -> ArrayState:
        return clone_state(self.inter_state)


@dataclass(frozen=True)
class RoundPlan:
    """Immutable record of a server sampling decision."""

    round_index: int
    participating_clients: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.round_index < 1:
            raise ValueError("round_index must be positive")
        if not self.participating_clients:
            raise ValueError("at least one participating client is required")
        if len(set(self.participating_clients)) != len(self.participating_clients):
            raise ValueError("participating client ids must be unique")
