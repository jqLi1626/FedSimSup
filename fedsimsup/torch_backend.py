"""Optional PyTorch backend for image experiments.

PyTorch is intentionally imported lazily.  Installing the package is therefore
enough to run the NumPy demo and unit tests; install ``requirements-torch.txt``
only when running CIFAR/ImageNet experiments.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Dict, List, Optional

import numpy as np

from .aggregation import compute_alpha, compute_beta
from .config import FedSimSupConfig
from .similarity import cosine_similarity_matrix
from .types import ClientDataset, RoundMetrics


def _require_torch():
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise ImportError(
            "The PyTorch backend requires torch. Install requirements-torch.txt "
            "or choose the dependency-free NumPy demo."
        ) from exc
    return torch, nn, DataLoader, TensorDataset


def build_lenet(num_classes: int, in_channels: int = 3, image_size: int = 32):
    """Build the LeNet-style inter-learning model used in the paper."""

    torch, nn, _, _ = _require_torch()

    class LeNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(in_channels, 6, kernel_size=5, padding=2),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(6, 16, kernel_size=5, padding=2),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )
            with torch.no_grad():
                probe = torch.zeros(1, in_channels, image_size, image_size)
                flattened = int(np.prod(self.features(probe).shape[1:]))
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(flattened, 120),
                nn.ReLU(inplace=True),
                nn.Linear(120, 84),
                nn.ReLU(inplace=True),
                nn.Linear(84, num_classes),
            )

        def forward(self, inputs):
            return self.classifier(self.features(inputs))

    return LeNet()


def build_tiny_supervisor(num_classes: int, in_channels: int = 3, image_size: int = 32):
    """Build a lower-capacity local supervisor.

    The supervisor is never sent to the server.  Its smaller hidden layer is a
    practical analogue of the paper's proportional parameter reduction.
    """

    torch, nn, _, _ = _require_torch()

    class TinySupervisor(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(in_channels, 2, kernel_size=5, padding=2),
                nn.ReLU(inplace=True),
                nn.AvgPool2d(2),
                nn.Conv2d(2, 4, kernel_size=5, padding=2),
                nn.ReLU(inplace=True),
                nn.AvgPool2d(2),
            )
            with torch.no_grad():
                probe = torch.zeros(1, in_channels, image_size, image_size)
                flattened = int(np.prod(self.features(probe).shape[1:]))
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(flattened, 20),
                nn.ReLU(inplace=True),
                nn.Linear(20, num_classes),
            )

        def forward(self, inputs):
            return self.classifier(self.features(inputs))

    return TinySupervisor()


def build_mlp_supervisor(num_classes: int, in_channels: int = 3, image_size: int = 32):
    """Build a flat MLP supervisor for resource-constrained clients."""

    _, nn, _, _ = _require_torch()

    class MLPSupervisor(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.network = nn.Sequential(
                nn.Flatten(),
                nn.Linear(in_channels * image_size * image_size, 64),
                nn.ReLU(inplace=True),
                nn.Linear(64, num_classes),
            )

        def forward(self, inputs):
            return self.network(inputs)

    return MLPSupervisor()


def build_transformer_supervisor(
    num_classes: int,
    in_channels: int = 3,
    image_size: int = 32,
    patch_size: int = 4,
):
    """Build a compact vision-transformer supervisor.

    This randomly initialized model supports clients that use different
    supervisor architectures on a single GPU.
    """

    _, nn, _, _ = _require_torch()
    if image_size % patch_size:
        raise ValueError("image_size must be divisible by patch_size")

    class TransformerSupervisor(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            embed_dim = 32
            self.patch_embed = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
            layer = nn.TransformerEncoderLayer(
                d_model=embed_dim, nhead=4, dim_feedforward=64, batch_first=True
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=1)
            self.head = nn.Linear(embed_dim, num_classes)

        def forward(self, inputs):
            tokens = self.patch_embed(inputs).flatten(2).transpose(1, 2)
            encoded = self.encoder(tokens)
            return self.head(encoded.mean(dim=1))

    return TransformerSupervisor()


def supervisor_factory(name: str, *, in_channels: int = 3, image_size: int = 32):
    """Return a named supervisor factory (``tiny``, ``mlp``, or ``transformer``)."""

    factories = {
        "tiny": build_tiny_supervisor,
        "cnn": build_tiny_supervisor,
        "mlp": build_mlp_supervisor,
        "transformer": build_transformer_supervisor,
    }
    key = name.lower()
    if key not in factories:
        raise ValueError("supervisor must be tiny, cnn, mlp, or transformer")
    builder = factories[key]
    return lambda num_classes: builder(num_classes, in_channels=in_channels, image_size=image_size)


def _clone_state(state: Mapping[str, Any], device: str = "cpu") -> Dict[str, Any]:
    return {key: value.detach().to(device).clone() for key, value in state.items()}


def _prepare_inputs(values: np.ndarray) -> np.ndarray:
    """Convert common image layouts to float ``NCHW`` tensors."""

    values = np.asarray(values)
    if values.ndim == 4 and values.shape[-1] in (1, 3, 4):
        values = np.transpose(values, (0, 3, 1, 2))
    if values.dtype == np.uint8:
        values = values.astype(np.float32) / 255.0
    return values.astype(np.float32, copy=False)


def _weighted_state_average(states: Sequence[Mapping[str, Any]], weights: Sequence[float]):
    if not states:
        raise ValueError("at least one state is required")
    total = float(sum(weights))
    if total <= 0:
        weights = [1.0] * len(states)
        total = float(len(states))
    result: Dict[str, Any] = {}
    for key in states[0]:
        first = states[0][key]
        if not first.is_floating_point() and not first.is_complex():
            # Integer buffers (e.g. BatchNorm counters) cannot be averaged.
            result[key] = first.clone()
            continue
        value = first * (float(weights[0]) / total)
        for state, weight in zip(states[1:], weights[1:]):
            value = value + state[key] * (float(weight) / total)
        result[key] = value
    return result


class TorchFedSimSup:
    """FedSimSup trainer for ``torch.nn.Module`` models.

    ``model_factory`` creates the server-managed inter-learning model and
    ``supervisor_factories`` may vary per client, demonstrating the paper's
    support for heterogeneous supervisor architectures.
    """

    def __init__(
        self,
        clients: Sequence[ClientDataset],
        *,
        num_classes: int,
        config: Optional[FedSimSupConfig] = None,
        model_factory: Optional[Callable[[int], Any]] = None,
        supervisor_factories: Optional[Sequence[Callable[[int], Any]]] = None,
    ) -> None:
        torch, _, _, _ = _require_torch()
        if not clients:
            raise ValueError("at least one client is required")
        self.torch = torch
        self.clients = list(clients)
        self.num_classes = num_classes
        if any(client.num_classes != num_classes for client in self.clients):
            raise ValueError("client label spaces must match num_classes")
        self.config = (config or FedSimSupConfig()).with_num_clients(len(clients))
        self.device = torch.device(self.config.device)
        model_factory = model_factory or (lambda classes: build_lenet(classes))
        if supervisor_factories is None:
            supervisor_factories = [lambda classes: build_tiny_supervisor(classes)] * len(clients)
        if len(supervisor_factories) != len(clients):
            raise ValueError("one supervisor factory is required per client")
        torch.manual_seed(self.config.seed)
        base = model_factory(num_classes).to(self.device)
        base_state = _clone_state(base.state_dict(), self.device)
        self.inter_models = [model_factory(num_classes).to(self.device) for _ in clients]
        for model in self.inter_models:
            model.load_state_dict(base_state)
        self.supervisor_models = [factory(num_classes).to(self.device) for factory in supervisor_factories]
        self.similarity = cosine_similarity_matrix([client.label_proportions for client in clients])
        self.rng = np.random.default_rng(self.config.seed)
        self.current_round = 0
        self.history: List[RoundMetrics] = []

    def _loader(self, client: ClientDataset):
        _, _, DataLoader, TensorDataset = _require_torch()
        x_tensor = self.torch.from_numpy(_prepare_inputs(client.x_train))
        y_tensor = self.torch.from_numpy(np.asarray(client.y_train, dtype=np.int64))
        dataset = TensorDataset(x_tensor, y_tensor)
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
            pin_memory=self.device.type == "cuda",
        )

    def _local_update(self, client_id: int) -> None:
        torch = self.torch
        theta = self.inter_models[client_id]
        supervisor = self.supervisor_models[client_id]
        loader = self._loader(self.clients[client_id])
        criterion = torch.nn.CrossEntropyLoss()
        theta_start = _clone_state(theta.state_dict(), self.device)
        # Eq. (11): update only the supervisor while theta is fixed.
        theta.eval()
        for parameter in theta.parameters():
            parameter.requires_grad_(False)
        supervisor.train()
        for parameter in supervisor.parameters():
            parameter.requires_grad_(True)
        if self.config.supervisor_epochs:
            optimizer = torch.optim.SGD(
                supervisor.parameters(), lr=self.config.learning_rate, weight_decay=self.config.weight_decay
            )
            for _ in range(self.config.supervisor_epochs):
                for inputs, labels in loader:
                    inputs, labels = inputs.to(self.device), labels.to(self.device)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.no_grad():
                        inter_logits = theta(inputs)
                    loss = criterion(inter_logits + supervisor(inputs), labels)
                    loss.backward()
                    if self.config.gradient_clip:
                        torch.nn.utils.clip_grad_norm_(supervisor.parameters(), self.config.gradient_clip)
                    optimizer.step()
        # Eq. (12): fix the updated supervisor and optimize theta.
        supervisor.eval()
        for parameter in supervisor.parameters():
            parameter.requires_grad_(False)
        theta.load_state_dict(theta_start)
        theta.train()
        for parameter in theta.parameters():
            parameter.requires_grad_(True)
        optimizer = torch.optim.SGD(
            theta.parameters(), lr=self.config.learning_rate, weight_decay=self.config.weight_decay
        )
        for _ in range(self.config.inter_epochs):
            for inputs, labels in loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    supervisor_logits = supervisor(inputs)
                loss = criterion(theta(inputs) + supervisor_logits, labels)
                loss.backward()
                if self.config.gradient_clip:
                    torch.nn.utils.clip_grad_norm_(theta.parameters(), self.config.gradient_clip)
                optimizer.step()

    def _server_update(self, participating: np.ndarray) -> tuple[float, List[float]]:
        selected = [int(i) for i in participating]
        uploaded = [_clone_state(self.inter_models[i].state_dict(), self.device) for i in selected]
        selected_samples = float(sum(self.clients[i].num_samples for i in selected))
        beta = compute_beta(self.current_round, self.config.rounds, self.config.c, self.config.gamma)
        alphas: List[float] = []
        selected_set = set(selected)
        for client_id in range(len(self.clients)):
            if client_id in selected_set:
                continue
            alpha = compute_alpha(
                self.current_round,
                self.config.rounds,
                selected_samples,
                self.clients[client_id].num_samples,
                len(selected),
                self.config.c,
                self.config.gamma,
            )
            peer_states = uploaded
            peer_weights = self.similarity[client_id, participating].tolist()
            peer_average = _weighted_state_average(peer_states, peer_weights)
            current = _clone_state(self.inter_models[client_id].state_dict(), self.device)
            mixed = {
                key: (1.0 - alpha) * current[key] + alpha * peer_average[key]
                if current[key].is_floating_point() or current[key].is_complex()
                else current[key]
                for key in current
            }
            self.inter_models[client_id].load_state_dict(mixed)
            alphas.append(alpha)
        return beta, alphas

    def evaluate(self) -> Dict[str, float]:
        torch = self.torch
        losses: List[float] = []
        accuracies: List[float] = []
        counts: List[int] = []
        criterion = torch.nn.CrossEntropyLoss()
        for client_id, client in enumerate(self.clients):
            inputs = torch.from_numpy(_prepare_inputs(client.x_test)).to(self.device)
            labels = torch.from_numpy(np.asarray(client.y_test, dtype=np.int64)).to(self.device)
            if len(client.y_test) == 0:
                losses.append(0.0)
                accuracies.append(0.0)
                counts.append(0)
                continue
            with torch.no_grad():
                self.inter_models[client_id].eval()
                self.supervisor_models[client_id].eval()
                logits = self.inter_models[client_id](inputs) + self.supervisor_models[client_id](inputs)
                loss = criterion(logits, labels)
                accuracy = (logits.argmax(dim=1) == labels).float().mean()
            losses.append(float(loss.item()))
            accuracies.append(float(accuracy.item()))
            counts.append(len(client.y_test))
        weights = np.asarray(counts, dtype=float)
        if not np.any(weights > 0):
            weights = np.ones_like(weights)
        return {
            "mean_loss": float(np.mean(losses)),
            "mean_accuracy": float(np.mean(accuracies)),
            "weighted_accuracy": float(np.average(accuracies, weights=weights)),
        }

    def run(self, callback: Optional[Callable[[RoundMetrics], None]] = None) -> List[RoundMetrics]:
        last_metrics: Optional[Dict[str, float]] = None
        while self.current_round < self.config.rounds:
            self.current_round += 1
            participating = np.sort(
                self.rng.choice(len(self.clients), size=self.config.clients_per_round, replace=False)
            )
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
            record = RoundMetrics(
                round=self.current_round,
                participating_clients=[int(i) for i in participating],
                mean_accuracy=last_metrics["mean_accuracy"],
                weighted_accuracy=last_metrics["weighted_accuracy"],
                mean_loss=last_metrics["mean_loss"],
                alpha_mean=float(np.mean(alphas)) if alphas else 0.0,
                beta=beta,
            )
            self.history.append(record)
            if callback is not None:
                callback(record)
        return list(self.history)
