"""NumPy controls for similarity weighting and model architecture."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .config import FedSimSupConfig
from .models import SoftmaxLinear, train_state
from .server import SimilarityServer
from .simulator import FedSimSupNumpy
from .types import ClientDataset


class FedSimSupNoSimilarity(FedSimSupNumpy):
    """FedSimSup with Eq. (7)'s peer weights replaced by a uniform average."""

    def __init__(
        self,
        clients: Sequence[ClientDataset],
        *,
        config: Optional[FedSimSupConfig] = None,
        model: Optional[SoftmaxLinear] = None,
        supervisor_scale: float = 1.0 / 6.0,
    ) -> None:
        super().__init__(
            clients,
            config=config,
            model=model,
            supervisor_scale=supervisor_scale,
        )
        self.similarity = np.ones_like(self.similarity)
        self.server = SimilarityServer(
            self.similarity,
            [client.num_samples for client in self.clients],
            self.config,
        )


class FedSimSupSerial(FedSimSupNumpy):
    """Serial ablation: train only the inter-learning model locally."""

    def _local_update(self, client_id: int) -> None:
        client = self.clients[client_id]
        local_rng = np.random.default_rng(self.config.seed + 1009 * (self.current_round + 1) + client_id)
        self.inter_states[client_id] = train_state(
            self.model,
            self.inter_states[client_id],
            None,
            client.x_train,
            client.y_train,
            epochs=self.config.supervisor_epochs + self.config.inter_epochs,
            learning_rate=self.config.learning_rate,
            batch_size=self.config.batch_size,
            rng=local_rng,
            weight_decay=self.config.weight_decay,
            gradient_clip=self.config.gradient_clip,
        )
        # Keep a zero supervisor so evaluation remains the same single-model
        # output and no stale local branch contributes to the ablation.
        self.supervisor_states[client_id] = {
            key: np.zeros_like(value) for key, value in self.supervisor_states[client_id].items()
        }
