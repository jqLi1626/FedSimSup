"""NumPy softmax classifier for CPU simulations.

The optional ``torch_backend`` module provides image models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, MutableMapping, Optional

import numpy as np

from .types import ArrayState


def clone_state(state: Mapping[str, np.ndarray]) -> ArrayState:
    """Deep-copy a parameter mapping."""

    return {key: np.array(value, copy=True) for key, value in state.items()}


@dataclass
class SoftmaxLinear:
    """A linear classifier with cross-entropy training."""

    input_dim: int
    num_classes: int
    weight_scale: float = 0.02

    def __post_init__(self) -> None:
        if self.input_dim < 1 or self.num_classes < 2:
            raise ValueError("input_dim must be positive and num_classes at least two")

    def init_state(self, rng: np.random.Generator) -> ArrayState:
        return {
            "weight": rng.normal(0.0, self.weight_scale, size=(self.input_dim, self.num_classes)).astype(
                np.float32
            ),
            "bias": np.zeros(self.num_classes, dtype=np.float32),
        }

    def _features(self, x: np.ndarray) -> np.ndarray:
        features = np.asarray(x, dtype=np.float32)
        if features.ndim == 1:
            features = features[None, :]
        if features.ndim > 2:
            features = features.reshape(features.shape[0], -1)
        if features.ndim != 2 or features.shape[1] != self.input_dim:
            raise ValueError(f"expected features with shape (batch, {self.input_dim}), got {features.shape}")
        return features

    def logits(self, state: Mapping[str, np.ndarray], x: np.ndarray) -> np.ndarray:
        features = self._features(x)
        weight = np.asarray(state["weight"])
        bias = np.asarray(state["bias"])
        if weight.shape != (self.input_dim, self.num_classes):
            raise ValueError("state['weight'] has an incompatible shape")
        if bias.shape != (self.num_classes,):
            raise ValueError("state['bias'] has an incompatible shape")
        return features @ weight + bias

    def loss_and_grad(
        self,
        target_state: Mapping[str, np.ndarray],
        fixed_state: Optional[Mapping[str, np.ndarray]],
        x: np.ndarray,
        y: np.ndarray,
    ) -> tuple[float, ArrayState]:
        """Compute CE of ``target + fixed`` and gradient for ``target``.

        Keeping one model fixed is exactly the alternating local update in
        Eqs. (11)--(12) of the paper.
        """

        features = self._features(x)
        labels = np.asarray(y, dtype=np.int64)
        if labels.ndim != 1 or len(labels) != len(features):
            raise ValueError("labels must be one-dimensional and match the batch")
        target_logits = self.logits(target_state, features)
        combined = target_logits
        if fixed_state is not None:
            combined = combined + self.logits(fixed_state, features)
        shifted = combined - combined.max(axis=1, keepdims=True)
        exp_logits = np.exp(shifted)
        probabilities = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(np.maximum(probabilities[np.arange(len(labels)), labels], 1e-12)).mean()
        grad_logits = probabilities
        grad_logits[np.arange(len(labels)), labels] -= 1.0
        grad_logits /= len(labels)
        gradients: ArrayState = {
            "weight": features.T @ grad_logits,
            "bias": grad_logits.sum(axis=0),
        }
        return float(loss), gradients

    def predict(
        self,
        inter_state: Mapping[str, np.ndarray],
        supervisor_state: Optional[Mapping[str, np.ndarray]],
        x: np.ndarray,
    ) -> np.ndarray:
        logits = self.logits(inter_state, x)
        if supervisor_state is not None:
            logits = logits + self.logits(supervisor_state, x)
        return logits.argmax(axis=1)

    def evaluate(
        self,
        inter_state: Mapping[str, np.ndarray],
        supervisor_state: Optional[Mapping[str, np.ndarray]],
        x: np.ndarray,
        y: np.ndarray,
    ) -> tuple[float, float]:
        labels = np.asarray(y, dtype=np.int64)
        if labels.size == 0:
            return 0.0, 0.0
        loss, _ = self.loss_and_grad(inter_state, supervisor_state, x, labels)
        predictions = self.predict(inter_state, supervisor_state, x)
        return loss, float(np.mean(predictions == labels))


def _clip_gradients(gradients: MutableMapping[str, np.ndarray], max_norm: Optional[float]) -> None:
    if max_norm is None:
        return
    if max_norm <= 0:
        raise ValueError("max_norm must be positive")
    norm = float(np.sqrt(sum(np.sum(np.square(value)) for value in gradients.values())))
    if norm > max_norm:
        scale = max_norm / (norm + 1e-12)
        for key in gradients:
            gradients[key] *= scale


def train_state(
    model: SoftmaxLinear,
    target_state: Mapping[str, np.ndarray],
    fixed_state: Optional[Mapping[str, np.ndarray]],
    x: np.ndarray,
    y: np.ndarray,
    *,
    epochs: int,
    learning_rate: float,
    batch_size: int,
    rng: np.random.Generator,
    weight_decay: float = 0.0,
    gradient_clip: Optional[float] = 5.0,
    proximal_reference: Optional[Mapping[str, np.ndarray]] = None,
    proximal_mu: float = 0.0,
) -> ArrayState:
    """Run mini-batch SGD and return an updated copy of ``target_state``."""

    if epochs < 0:
        raise ValueError("epochs must be non-negative")
    if learning_rate <= 0 or batch_size < 1:
        raise ValueError("learning_rate and batch_size must be positive")
    if weight_decay < 0:
        raise ValueError("weight_decay must be non-negative")
    if proximal_mu < 0:
        raise ValueError("proximal_mu must be non-negative")
    if proximal_mu and proximal_reference is None:
        raise ValueError("proximal_reference is required when proximal_mu is non-zero")
    updated = clone_state(target_state)
    features = np.asarray(x)
    labels = np.asarray(y, dtype=np.int64)
    if len(features) != len(labels) or len(labels) == 0:
        raise ValueError("training arrays must be non-empty and have equal lengths")
    for _ in range(epochs):
        order = rng.permutation(len(labels))
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            _, gradients = model.loss_and_grad(updated, fixed_state, features[batch], labels[batch])
            if weight_decay:
                gradients["weight"] += weight_decay * updated["weight"]
            if proximal_mu:
                for key in updated:
                    gradients[key] += proximal_mu * (updated[key] - proximal_reference[key])
            _clip_gradients(gradients, gradient_clip)
            for key in updated:
                updated[key] -= learning_rate * gradients[key]
    return updated
