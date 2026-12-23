"""JSON configuration loading for the command-line runners."""

from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path
from typing import Any, Dict, Iterable, Set

_ARGUMENT_NAMES = {
    "num_clients": "clients",
    "num_classes": "classes",
    "samples_per_client": "samples",
    "test_samples_per_client": "test_samples",
    "feature_dim": "features",
    "dirichlet_alpha": "alpha",
    "participation_rate": "participation_rate",
    "supervisor_epochs": "supervisor_epochs",
    "inter_epochs": "inter_epochs",
    "batch_size": "batch_size",
    "learning_rate": "learning_rate",
    "C": "c",
    "c": "c",
    "gamma": "gamma",
    "rounds": "rounds",
    "seed": "seed",
    "outputs": "output",
}


def load_json(path: str | Path) -> Dict[str, Any]:
    """Load and validate a JSON object."""

    source = Path(path)
    with source.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"configuration {source} must contain a JSON object")
    return payload


def apply_json_config(args: Namespace) -> Namespace:
    """Apply values from ``args.config`` to an argparse namespace.

    Config files provide reproducible defaults.  Keeping this helper explicit
    avoids pulling a YAML dependency into the lightweight path.
    """

    config_path = getattr(args, "config", None)
    if config_path is None:
        return args
    payload = load_json(config_path)
    provided: Set[str] = set(getattr(args, "_provided_options", set()))
    for key, argument in _ARGUMENT_NAMES.items():
        if key in payload and hasattr(args, argument) and argument not in provided:
            value = payload[key]
            if argument == "output":
                value = Path(value)
            setattr(args, argument, value)
    return args


def provided_destinations(argv: Iterable[str]) -> Set[str]:
    """Map explicitly supplied long options to argparse destination names."""

    destinations: Set[str] = set()
    aliases = {value: value for value in _ARGUMENT_NAMES.values()}
    aliases.update({"test-samples": "test_samples", "participation-rate": "participation_rate"})
    for token in argv:
        if not token.startswith("--"):
            continue
        option = token[2:].split("=", 1)[0]
        option = option.replace("-", "_")
        destinations.add(aliases.get(option, option))
    return destinations
