"""NumPy FedSimSup simulator.

This is the executable reference path used by ``scripts/run_demo.py``.  It
implements Algorithm 1 directly and keeps the server/client boundary explicit:
only inter-learning model states and label-distribution metadata are used by
the server, while supervisors remain local.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .config import FedSimSupConfig
from .models import SoftmaxLinear, clone_state, train_state
from .protocol import RoundPlan
from .server import SimilarityServer
from .similarity import cosine_similarity_matrix
from .types import ArrayState, ClientDataset, RoundMetrics

RoundCallback = Callable[[RoundMetrics], None]


class FedSimSupNumpy:
    """Run FedSimSup on tabular/vector data with a softmax linear model."""

    def __init__(
        self,
        clients: Sequence[ClientDataset],
        *,
        config: Optional[FedSimSupConfig] = None,
        model: Optional[SoftmaxLinear] = None,
        supervisor_scale: float = 1.0 / 6.0,
    ) -> None:
        if not clients:
            raise ValueError("at least one client is required")
        self.clients = list(clients)
        num_classes = self.clients[0].num_classes
        first_features = np.asarray(self.clients[0].x_train).reshape(len(self.clients[0].x_train), -1)
        feature_dim = int(first_features.shape[1])
        if any(client.num_classes != num_classes for client in self.clients):
            raise ValueError("all clients must use the same number of classes")
        if any(
            np.asarray(client.x_train).reshape(len(client.x_train), -1).shape[1] != feature_dim
            for client in self.clients
        ):
            raise ValueError("all clients must use the same flattened feature dimension")
        self.config = (config or FedSimSupConfig()).with_num_clients(len(self.clients))
        self.model = model or SoftmaxLinear(feature_dim, num_classes)
        if self.model.input_dim != feature_dim or self.model.num_classes != num_classes:
            raise ValueError("model dimensions do not match the client datasets")
        self.supervisor_scale = float(supervisor_scale)
        if self.supervisor_scale <= 0:
            raise ValueError("supervisor_scale must be positive")
        self.rng = np.random.default_rng(self.config.seed)
        initial = self.model.init_state(self.rng)
        self.inter_states: List[ArrayState] = [clone_state(initial) for _ in self.clients]
        self.supervisor_states: List[ArrayState] = [
            {
                key: (value * self.supervisor_scale if key == "weight" else np.array(value, copy=True))
                for key, value in initial.items()
            }
            for _ in self.clients
        ]
        proportions = [client.label_proportions for client in self.clients]
        self.similarity = cosine_similarity_matrix(proportions)
        self.server = SimilarityServer(
            self.similarity,
            [client.num_samples for client in self.clients],
            self.config,
        )
        self.history: List[RoundMetrics] = []
        self.current_round = 0

    @property
    def num_clients(self) -> int:
        return len(self.clients)

    def _sample_clients(self) -> np.ndarray:
        count = self.config.clients_per_round
        return np.sort(self.rng.choice(self.num_clients, size=count, replace=False))

    def _local_update(self, client_id: int) -> None:
        client = self.clients[client_id]
        # Snapshot theta before either local update.  The supervisor observes
        # this unmodified inter-learning model (Eq. 11).
        theta_start = clone_state(self.inter_states[client_id])
        local_rng = np.random.default_rng(self.config.seed + 1009 * (self.current_round + 1) + client_id)
        supervisor = train_state(
            self.model,
            self.supervisor_states[client_id],
            theta_start,
            client.x_train,
            client.y_train,
            epochs=self.config.supervisor_epochs,
            learning_rate=self.config.learning_rate,
            batch_size=self.config.batch_size,
            rng=local_rng,
            weight_decay=self.config.weight_decay,
            gradient_clip=self.config.gradient_clip,
        )
        # The updated supervisor is then fixed while theta is optimized (Eq.
        # 12).  Only theta is uploaded to the server.
        theta = train_state(
            self.model,
            theta_start,
            supervisor,
            client.x_train,
            client.y_train,
            epochs=self.config.inter_epochs,
            learning_rate=self.config.learning_rate,
            batch_size=self.config.batch_size,
            rng=local_rng,
            weight_decay=self.config.weight_decay,
            gradient_clip=self.config.gradient_clip,
        )
        self.supervisor_states[client_id] = supervisor
        self.inter_states[client_id] = theta

    def _server_update(self, participating: np.ndarray) -> tuple[float, List[float]]:
        plan = RoundPlan(self.current_round, tuple(int(i) for i in participating))
        update = self.server.update(self.inter_states, plan)
        self.inter_states = update.states
        return update.beta, update.alphas

    def evaluate(self) -> Dict[str, float]:
        """Evaluate the personalized (inter + supervisor) model per client."""

        losses: List[float] = []
        accuracies: List[float] = []
        sample_counts: List[int] = []
        for client_id, client in enumerate(self.clients):
            loss, accuracy = self.model.evaluate(
                self.inter_states[client_id],
                self.supervisor_states[client_id],
                client.x_test,
                client.y_test,
            )
            losses.append(loss)
            accuracies.append(accuracy)
            sample_counts.append(len(client.y_test))
        weights = np.asarray(sample_counts, dtype=np.float64)
        if not np.any(weights > 0):
            weights = np.ones_like(weights)
        return {
            "mean_loss": float(np.mean(losses)),
            "mean_accuracy": float(np.mean(accuracies)),
            "weighted_accuracy": float(np.average(accuracies, weights=weights)),
        }

    def run(self, callback: Optional[RoundCallback] = None) -> List[RoundMetrics]:
        """Train for the configured number of rounds and return history."""

        last_metrics: Optional[Dict[str, float]] = None
        while self.current_round < self.config.rounds:
            self.current_round += 1
            participating = self._sample_clients()
            for client_id in participating:
                self._local_update(int(client_id))
            beta, alphas = self._server_update(participating)
            should_evaluate = (
                self.current_round == 1
                or self.current_round == self.config.rounds
                or self.current_round % self.config.eval_every == 0
            )
            if should_evaluate or last_metrics is None:
                last_metrics = self.evaluate()
            metrics = last_metrics
            record = RoundMetrics(
                round=self.current_round,
                participating_clients=[int(i) for i in participating],
                mean_accuracy=metrics["mean_accuracy"],
                weighted_accuracy=metrics["weighted_accuracy"],
                mean_loss=metrics["mean_loss"],
                alpha_mean=float(np.mean(alphas)) if alphas else 0.0,
                beta=beta,
            )
            self.history.append(record)
            if callback is not None:
                callback(record)
        return list(self.history)

    def save_history(self, path: str | Path) -> None:
        """Write metrics only; model checkpoints are intentionally not saved."""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = [record.as_dict() for record in self.history]
        destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
