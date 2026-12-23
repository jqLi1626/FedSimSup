"""CIFAR branch architectures for the FedSimSup comparison experiments."""

import numpy as np
import torch
from torch import nn

from .torch_backend import build_tiny_supervisor

DEIT_MODEL = "deit_tiny_patch16_224.fb_in1k"


def lenet(classes, widths, channels=3, side=32):
    a, b, hidden = widths
    pooled = ((side - 4) // 2 - 4) // 2
    return nn.Sequential(
        nn.Conv2d(channels, a, 5),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(a, b, 5),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(b * pooled**2, hidden),
        nn.ReLU(),
        nn.Linear(hidden, classes),
    )


def supervisor_types(clients, seed):
    """Assign each client one architecture for the duration of the experiment."""
    if clients < 3:
        raise ValueError("TCL requires at least three clients")
    rng = np.random.default_rng([seed, 4])
    while True:
        names = rng.choice(["T", "C", "L"], size=clients)
        if len(set(names)) == 3:
            return names.tolist()


class PretrainedInput(nn.Module):
    """Scale the common CIFAR view with device-resident buffers for CUDA graph replay."""

    def __init__(self, cfg):
        super().__init__()
        self.register_buffer("mean", 2 * torch.tensor(cfg["mean"]).view(1, 3, 1, 1) - 1)
        self.register_buffer("std", 2 * torch.tensor(cfg["std"]).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


def deit_supervisor(classes, weights):
    """Adapt the pretrained positional grid to 32px inputs and replace the classification head."""
    try:
        import timm
    except ImportError as exc:
        raise ImportError("Install requirements-tcl.txt to run heterogeneous supervisors") from exc

    overlay = {"file": str(weights)} if weights else None
    net = timm.create_model(
        DEIT_MODEL,
        pretrained=True,
        pretrained_cfg_overlay=overlay,
        img_size=32,
        num_classes=classes,
    )
    return nn.Sequential(PretrainedInput(net.pretrained_cfg), net)


def study_models(args, model, supervisor):
    """Return a shared-model template and the private modules used by each group."""
    if args.variant == "serial":
        # One extra hidden unit adds its incoming weights, bias and all class connections.
        per_unit = model[-3].in_features + 1 + args.classes
        extra = round(sum(p.numel() for p in supervisor.parameters()) / per_unit)
        network = lenet(args.classes, (32, 64, 512 + extra))
        return network[:-1], {"head": network[-1]}
    if args.variant == "tcl":
        return model, {
            "L": supervisor,
            "C": build_tiny_supervisor(args.classes),
            "T": deit_supervisor(args.classes, args.deit_weights),
        }
    return model, {"L": supervisor}


def group_accuracy(names, accuracy):
    """Compute client-mean accuracy for each supervisor group in the same run."""
    return {name: float(accuracy[np.array(names) == name].mean()) for name in ("T", "C", "L")}
