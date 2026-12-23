#!/usr/bin/env python3
"""Optional CIFAR-10 runner using the PyTorch backend.

The dataset and all outputs live outside Git-tracked source by default.  No
model checkpoint is written; only round-level metrics are exported.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from fedsimsup.config import FedSimSupConfig
from fedsimsup.experiment import write_history_csv
from fedsimsup.torch_backend import TorchFedSimSup, build_lenet, build_tiny_supervisor
from fedsimsup.torch_data import cifar10_clients


def main() -> int:
    parser = argparse.ArgumentParser(description="Run FedSimSup on CIFAR-10")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/cifar10"))
    parser.add_argument("--clients", type=int, default=50)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--rate", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args()
    clients = cifar10_clients(
        args.data,
        num_clients=args.clients,
        alpha=args.alpha,
        seed=args.seed,
        download=not args.no_download,
    )
    config = FedSimSupConfig(
        rounds=args.rounds,
        participation_rate=args.rate,
        supervisor_epochs=2,
        inter_epochs=2,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
        device="cuda" if __import__("torch").cuda.is_available() else "cpu",
    ).with_num_clients(len(clients))
    trainer = TorchFedSimSup(
        clients,
        num_classes=10,
        config=config,
        model_factory=lambda classes: build_lenet(classes, in_channels=3, image_size=32),
        supervisor_factories=[
            lambda classes: build_tiny_supervisor(classes, in_channels=3, image_size=32) for _ in clients
        ],
    )
    history = trainer.run()
    args.output.mkdir(parents=True, exist_ok=True)
    write_history_csv(history, args.output / "fedsimsup_history.csv")
    print(f"Finished {args.rounds} rounds; metrics written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
