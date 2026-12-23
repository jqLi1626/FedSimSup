#!/usr/bin/env python3
"""Generic optional image runner for CIFAR-10 and CIFAR-100."""

from __future__ import annotations

import argparse
from pathlib import Path

from fedsimsup.config import FedSimSupConfig
from fedsimsup.experiment import write_history_csv
from fedsimsup.torch_backend import TorchFedSimSup, build_lenet, supervisor_factory
from fedsimsup.torch_data import torchvision_clients


def main() -> int:
    parser = argparse.ArgumentParser(description="Run FedSimSup on a torchvision dataset")
    parser.add_argument("dataset", choices=["cifar10", "cifar100"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/image"))
    parser.add_argument("--clients", type=int, default=50)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--rate", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--supervisor", choices=["tiny", "mlp", "transformer"], default="tiny")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args()
    clients = torchvision_clients(
        args.dataset,
        args.data,
        num_clients=args.clients,
        alpha=args.alpha,
        seed=args.seed,
        download=not args.no_download,
    )
    classes = 10 if args.dataset == "cifar10" else 100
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
    supervisor = supervisor_factory(args.supervisor, in_channels=3, image_size=32)
    trainer = TorchFedSimSup(
        clients,
        num_classes=classes,
        config=config,
        model_factory=lambda count: build_lenet(count, in_channels=3, image_size=32),
        supervisor_factories=[supervisor for _ in clients],
    )
    history = trainer.run()
    args.output.mkdir(parents=True, exist_ok=True)
    write_history_csv(history, args.output / f"{args.dataset}_fedsimsup_history.csv")
    print(f"Finished {args.dataset} for {args.rounds} rounds; metrics written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
