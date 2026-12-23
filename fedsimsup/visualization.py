"""Optional plotting helpers for experiment reports."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .types import ClientDataset, RoundMetrics


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("plotting requires matplotlib") from exc
    return plt


def plot_history(
    results: Mapping[str, Sequence[RoundMetrics]],
    path: str | Path,
    *,
    dark: bool = False,
) -> None:
    """Plot weighted accuracy and loss for one or more methods."""

    plt = _pyplot()
    if dark:
        plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    palette = plt.get_cmap("viridis")
    for index, (method, history) in enumerate(results.items()):
        rounds = [item.round for item in history]
        color = palette(index / max(1, len(results) - 1))
        axes[0].plot(rounds, [item.weighted_accuracy for item in history], label=method, lw=2, color=color)
        axes[1].plot(rounds, [item.mean_loss for item in history], label=method, lw=2, color=color)
    axes[0].set(title="Personalized accuracy", xlabel="Communication round", ylabel="Accuracy")
    axes[1].set(title="Evaluation loss", xlabel="Communication round", ylabel="Cross-entropy")
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend(frameon=False)
    fig.savefig(Path(path), dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_client_distributions(clients: Sequence[ClientDataset], path: str | Path) -> None:
    """Visualize the label proportions used to compute server similarity."""

    plt = _pyplot()
    matrix = np.asarray([client.label_proportions for client in clients])
    fig, axis = plt.subplots(figsize=(max(6, matrix.shape[1] * 0.6), max(3, matrix.shape[0] * 0.25)))
    image = axis.imshow(matrix, aspect="auto", cmap="magma", vmin=0, vmax=max(1e-9, matrix.max()))
    axis.set(xlabel="Class", ylabel="Client", title="Local label proportions")
    fig.colorbar(image, ax=axis, label="Proportion", fraction=0.03, pad=0.02)
    fig.savefig(Path(path), dpi=180, bbox_inches="tight")
    plt.close(fig)
