"""Experiment orchestration and report serialization."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

from .ablations import FedSimSupNoSimilarity, FedSimSupSerial
from .baselines import FedAvgNumpy, FedProxNumpy, LocalOnlyNumpy
from .config import FedSimSupConfig
from .metrics import best_round, history_rows
from .simulator import FedSimSupNumpy
from .types import ClientDataset, RoundMetrics


def run_method(
    method: str,
    clients: Sequence[ClientDataset],
    *,
    config: Optional[FedSimSupConfig] = None,
) -> List[RoundMetrics]:
    """Run one method using an isolated trainer and deterministic seed."""

    key = method.lower().replace("-", "")
    runners = {
        "fedsimsup": FedSimSupNumpy,
        "local": LocalOnlyNumpy,
        "fedavg": FedAvgNumpy,
        "fedprox": FedProxNumpy,
        "fedsimsupnosimilarity": FedSimSupNoSimilarity,
        "fedsimsupserial": FedSimSupSerial,
    }
    if key not in runners:
        raise ValueError(f"unsupported method {method!r}; choose from {sorted(runners)}")
    return runners[key](clients, config=config).run()


def compare_methods(
    methods: Iterable[str],
    clients: Sequence[ClientDataset],
    *,
    config: Optional[FedSimSupConfig] = None,
) -> Dict[str, List[RoundMetrics]]:
    """Run several methods and return their round histories."""

    results: Dict[str, List[RoundMetrics]] = {}
    for method in methods:
        results[method] = run_method(method, clients, config=config)
    return results


def make_report(results: Mapping[str, Sequence[RoundMetrics]]) -> Dict[str, object]:
    """Create a compact, JSON-serializable comparison report."""

    methods: Dict[str, object] = {}
    for method, history in results.items():
        winner = best_round(history)
        methods[method] = {
            "rounds": history_rows(history),
            "best_round": winner.round,
            "best_weighted_accuracy": winner.weighted_accuracy,
            "final_weighted_accuracy": history[-1].weighted_accuracy,
        }
    return {"methods": methods}


def write_report(results: Mapping[str, Sequence[RoundMetrics]], path: str | Path) -> None:
    """Write a report without serializing model parameters or datasets."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(make_report(results), indent=2) + "\n", encoding="utf-8")


def write_history_csv(history: Sequence[RoundMetrics], path: str | Path) -> None:
    """Write round metrics as a human-readable CSV file."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = history_rows(history)
    fields = ["round", "mean_accuracy", "weighted_accuracy", "mean_loss", "alpha_mean", "beta"]
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in fields})
