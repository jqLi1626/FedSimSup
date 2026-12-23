"""Server-side FedSimSup orchestration, independent of model backend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Mapping, Sequence

import numpy as np

from .aggregation import compute_alpha, compute_beta, mix_with_similarity
from .config import FedSimSupConfig
from .protocol import ClientUpdate, RoundPlan
from .types import ArrayState


@dataclass(frozen=True)
class ServerUpdate:
    """Result of applying one similarity-aware server round."""

    states: List[ArrayState]
    beta: float
    alphas: List[float]
    uploads: List[ClientUpdate]


class SimilarityServer:
    """Apply Eqs. (6)--(10) to per-client inter-learning states."""

    def __init__(
        self,
        similarity: np.ndarray,
        sample_counts: Sequence[int],
        config: FedSimSupConfig,
    ) -> None:
        matrix = np.asarray(similarity, dtype=np.float64)
        counts = np.asarray(sample_counts, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("similarity must be a square matrix")
        if len(counts) != matrix.shape[0] or np.any(counts <= 0):
            raise ValueError("one positive sample count is required per client")
        if np.any(matrix < 0) or not np.isfinite(matrix).all():
            raise ValueError("similarity values must be finite and non-negative")
        self.similarity = matrix
        self.sample_counts = counts
        self.config = config.with_num_clients(len(counts))

    def update(
        self,
        inter_states: Sequence[Mapping[str, np.ndarray]],
        plan: RoundPlan,
    ) -> ServerUpdate:
        """Return new states after preserving uploads and mixing inactive clients."""

        if len(inter_states) != len(self.sample_counts):
            raise ValueError("one inter-learning state is required per client")
        if any(client_id < 0 or client_id >= len(inter_states) for client_id in plan.participating_clients):
            raise ValueError("plan contains an unknown client id")
        selected = list(plan.participating_clients)
        uploads = [
            ClientUpdate(client_id, inter_states[client_id], int(self.sample_counts[client_id]))
            for client_id in selected
        ]
        uploaded_states = [upload.public_state() for upload in uploads]
        selected_samples = float(sum(upload.sample_count for upload in uploads))
        beta = compute_beta(plan.round_index, self.config.rounds, self.config.c, self.config.gamma)
        states = [{key: np.array(value, copy=True) for key, value in state.items()} for state in inter_states]
        alphas: List[float] = []
        selected_set = set(selected)
        for client_id in range(len(states)):
            if client_id in selected_set:
                continue
            alpha = compute_alpha(
                plan.round_index,
                self.config.rounds,
                selected_samples,
                self.sample_counts[client_id],
                len(selected),
                self.config.c,
                self.config.gamma,
            )
            states[client_id] = mix_with_similarity(
                states[client_id],
                uploaded_states,
                self.similarity[client_id, selected],
                alpha,
            )
            alphas.append(alpha)
        return ServerUpdate(states=states, beta=beta, alphas=alphas, uploads=uploads)
