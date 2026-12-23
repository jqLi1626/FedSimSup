"""Configuration objects shared by the reference runners."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class FedSimSupConfig:
    """Training and aggregation settings for FedSimSup.

    The CPU demo defaults to 30 rounds. The image training commands load
    their defaults from the dataset presets.
    """

    rounds: int = 30
    participation_rate: float = 0.2
    supervisor_epochs: int = 1
    inter_epochs: int = 1
    batch_size: int = 32
    learning_rate: float = 0.15
    c: float = 40.0
    gamma: float = 3.0 / 7.0
    seed: int = 7
    num_clients: int = 1
    eval_every: int = 1
    weight_decay: float = 0.0
    gradient_clip: Optional[float] = 5.0
    num_workers: int = 0
    device: str = "cpu"
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.rounds < 1:
            raise ValueError("rounds must be positive")
        if not 0.0 < self.participation_rate <= 1.0:
            raise ValueError("participation_rate must be in (0, 1]")
        if self.supervisor_epochs < 0 or self.inter_epochs < 1:
            raise ValueError("supervisor_epochs must be >= 0 and inter_epochs positive")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.c <= 0 or self.gamma <= 0:
            raise ValueError("c and gamma must be positive")
        if self.eval_every < 1:
            raise ValueError("eval_every must be positive")
        if self.num_clients < 1:
            raise ValueError("num_clients must be positive")

    @property
    def clients_per_round(self) -> int:
        """Number of clients sampled by the server in each round.

        The paper writes ``max(1, n*r)``.  We use the ceiling so a non-integral
        rate never silently samples fewer clients than requested.
        """

        return max(1, math.ceil(self.num_clients * self.participation_rate))

    def with_num_clients(self, num_clients: int) -> "FedSimSupConfig":
        """Return a copy carrying the client count used by ``clients_per_round``."""

        if num_clients < 1:
            raise ValueError("num_clients must be positive")
        values = self.__dict__.copy()
        values["num_clients"] = num_clients
        return FedSimSupConfig(**values)
