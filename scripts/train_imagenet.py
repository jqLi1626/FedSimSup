#!/usr/bin/env python3
"""Optional ImageFolder runner for ILSVRC/Tiny-ImageNet style directories."""

from __future__ import annotations

import argparse
from pathlib import Path

from fedsimsup.config import FedSimSupConfig
from fedsimsup.experiment import write_history_csv
from fedsimsup.torch_backend import TorchFedSimSup, build_lenet, supervisor_factory
from fedsimsup.torch_data import imagefolder_clients


def main() -> int:
    parser = argparse.ArgumentParser(description="Run FedSimSup on ImageFolder data")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/imagenet"))
    parser.add_argument("--clients", type=int, default=100)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--rate", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--supervisor", choices=["tiny", "mlp", "transformer"], default="tiny")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    clients = imagefolder_clients(
        args.train,
        args.val,
        num_clients=args.clients,
        alpha=args.alpha,
        image_size=args.image_size,
        max_samples=args.max_samples,
        seed=args.seed,
    )
    classes = clients[0].num_classes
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
    supervisor = supervisor_factory(args.supervisor, in_channels=3, image_size=args.image_size)
    trainer = TorchFedSimSup(
        clients,
        num_classes=classes,
        config=config,
        model_factory=lambda count: build_lenet(count, in_channels=3, image_size=args.image_size),
        supervisor_factories=[supervisor for _ in clients],
    )
    history = trainer.run()
    args.output.mkdir(parents=True, exist_ok=True)
    write_history_csv(history, args.output / "imagenet_fedsimsup_history.csv")
    print(f"Finished ImageFolder training; metrics written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
