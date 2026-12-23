"""Compact NumPy baselines for sanity checks and ablations."""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

from .aggregation import weighted_average
from .config import FedSimSupConfig
from .models import SoftmaxLinear, clone_state, train_state
from .types import ArrayState, ClientDataset, RoundMetrics


def _evaluate_states(
    model: SoftmaxLinear,
    states: Sequence[Mapping[str, np.ndarray]],
    clients: Sequence[ClientDataset],
) -> Dict[str, float]:
    losses: List[float] = []
    accuracies: List[float] = []
    counts: List[int] = []
    for state, client in zip(states, clients):
        loss, accuracy = model.evaluate(state, None, client.x_test, client.y_test)
        losses.append(loss)
        accuracies.append(accuracy)
        counts.append(len(client.y_test))
    weights = np.asarray(counts, dtype=float)
    if not np.any(weights > 0):
        weights = np.ones_like(weights)
    return {
        "mean_loss": float(np.mean(losses)),
        "mean_accuracy": float(np.mean(accuracies)),
        "weighted_accuracy": float(np.average(accuracies, weights=weights)),
    }


class _SingleModelRunner:
    """Shared implementation for FedAvg and FedProx."""

    method_name = "FedAvg"
    proximal_mu = 0.0

    def __init__(
        self,
        clients: Sequence[ClientDataset],
        *,
        config: Optional[FedSimSupConfig] = None,
        model: Optional[SoftmaxLinear] = None,
    ) -> None:
        if not clients:
            raise ValueError("at least one client is required")
        self.clients = list(clients)
        if any(client.num_classes != clients[0].num_classes for client in self.clients):
            raise ValueError("all clients must use the same number of classes")
        feature_dim = int(np.asarray(clients[0].x_train).reshape(len(clients[0].x_train), -1).shape[1])
        if any(
            np.asarray(client.x_train).reshape(len(client.x_train), -1).shape[1] != feature_dim
            for client in self.clients
        ):
            raise ValueError("all clients must use the same flattened feature dimension")
        self.model = model or SoftmaxLinear(feature_dim, clients[0].num_classes)
        if self.model.input_dim != feature_dim or self.model.num_classes != clients[0].num_classes:
            raise ValueError("model dimensions do not match the client datasets")
        self.config = (config or FedSimSupConfig()).with_num_clients(len(clients))
        self.rng = np.random.default_rng(self.config.seed)
        initial = self.model.init_state(self.rng)
        self.global_state = clone_state(initial)
        self.local_states: List[ArrayState] = [clone_state(initial) for _ in clients]
        self.history: List[RoundMetrics] = []
        self.current_round = 0

    def run(self) -> List[RoundMetrics]:
        while self.current_round < self.config.rounds:
            self.current_round += 1
            participating = np.sort(
                self.rng.choice(len(self.clients), size=self.config.clients_per_round, replace=False)
            )
            updates: List[ArrayState] = []
            weights: List[float] = []
            for client_id in participating:
                client_id = int(client_id)
                local_rng = np.random.default_rng(self.config.seed + 2003 * self.current_round + client_id)
                update = train_state(
                    self.model,
                    self.global_state,
                    None,
                    self.clients[client_id].x_train,
                    self.clients[client_id].y_train,
                    epochs=self.config.inter_epochs,
                    learning_rate=self.config.learning_rate,
                    batch_size=self.config.batch_size,
                    rng=local_rng,
                    weight_decay=self.config.weight_decay,
                    gradient_clip=self.config.gradient_clip,
                    proximal_reference=self.global_state,
                    proximal_mu=self.proximal_mu,
                )
                updates.append(update)
                weights.append(float(self.clients[client_id].num_samples))
            self.global_state = weighted_average(updates, weights)
            self.local_states = [clone_state(self.global_state) for _ in self.clients]
            metrics = _evaluate_states(self.model, self.local_states, self.clients)
            self.history.append(
                RoundMetrics(
                    round=self.current_round,
                    participating_clients=[int(i) for i in participating],
                    mean_accuracy=metrics["mean_accuracy"],
                    weighted_accuracy=metrics["weighted_accuracy"],
                    mean_loss=metrics["mean_loss"],
                    alpha_mean=0.0,
                    beta=1.0,
                )
            )
        return list(self.history)


class FedAvgNumpy(_SingleModelRunner):
    """FedAvg with sample-count weighted server averaging."""

    method_name = "FedAvg"


class FedProxNumpy(_SingleModelRunner):
    """FedProx using the proximal penalty around the round's global model."""

    method_name = "FedProx"

    def __init__(self, *args, proximal_mu: float = 1.0, **kwargs) -> None:
        if proximal_mu < 0:
            raise ValueError("proximal_mu must be non-negative")
        self.proximal_mu = proximal_mu
        super().__init__(*args, **kwargs)


class LocalOnlyNumpy:
    """Independent local training baseline with no server communication."""

    method_name = "Local"

    def __init__(
        self,
        clients: Sequence[ClientDataset],
        *,
        config: Optional[FedSimSupConfig] = None,
        model: Optional[SoftmaxLinear] = None,
    ) -> None:
        if not clients:
            raise ValueError("at least one client is required")
        self.clients = list(clients)
        if any(client.num_classes != clients[0].num_classes for client in self.clients):
            raise ValueError("all clients must use the same number of classes")
        feature_dim = int(np.asarray(clients[0].x_train).reshape(len(clients[0].x_train), -1).shape[1])
        if any(
            np.asarray(client.x_train).reshape(len(client.x_train), -1).shape[1] != feature_dim
            for client in self.clients
        ):
            raise ValueError("all clients must use the same flattened feature dimension")
        self.model = model or SoftmaxLinear(feature_dim, clients[0].num_classes)
        if self.model.input_dim != feature_dim or self.model.num_classes != clients[0].num_classes:
            raise ValueError("model dimensions do not match the client datasets")
        self.config = (config or FedSimSupConfig()).with_num_clients(len(clients))
        self.rng = np.random.default_rng(self.config.seed)
        initial = self.model.init_state(self.rng)
        self.local_states: List[ArrayState] = [clone_state(initial) for _ in clients]
        self.history: List[RoundMetrics] = []
        self.current_round = 0

    def run(self) -> List[RoundMetrics]:
        while self.current_round < self.config.rounds:
            self.current_round += 1
            for client_id, client in enumerate(self.clients):
                local_rng = np.random.default_rng(self.config.seed + 3001 * self.current_round + client_id)
                self.local_states[client_id] = train_state(
                    self.model,
                    self.local_states[client_id],
                    None,
                    client.x_train,
                    client.y_train,
                    epochs=self.config.inter_epochs,
                    learning_rate=self.config.learning_rate,
                    batch_size=self.config.batch_size,
                    rng=local_rng,
                    weight_decay=self.config.weight_decay,
                    gradient_clip=self.config.gradient_clip,
                )
            metrics = _evaluate_states(self.model, self.local_states, self.clients)
            self.history.append(
                RoundMetrics(
                    round=self.current_round,
                    participating_clients=list(range(len(self.clients))),
                    mean_accuracy=metrics["mean_accuracy"],
                    weighted_accuracy=metrics["weighted_accuracy"],
                    mean_loss=metrics["mean_loss"],
                    alpha_mean=0.0,
                    beta=1.0,
                )
            )
        return list(self.history)


def run_baseline(
    name: str,
    clients: Sequence[ClientDataset],
    *,
    config: Optional[FedSimSupConfig] = None,
) -> List[RoundMetrics]:
    """Dispatch a named baseline (``local``, ``fedavg``, or ``fedprox``)."""

    normalized = name.lower().replace("-", "")
    runner_cls = {
        "local": LocalOnlyNumpy,
        "fedavg": FedAvgNumpy,
        "fedprox": FedProxNumpy,
    }.get(normalized)
    if runner_cls is None:
        raise ValueError("name must be local, fedavg, or fedprox")
    return runner_cls(clients, config=config).run()
