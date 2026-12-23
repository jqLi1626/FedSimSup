"""Command-line entry points for CPU simulations and method comparisons."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable

from .config import FedSimSupConfig
from .config_io import apply_json_config, provided_destinations
from .data import make_synthetic_federated, summarize_clients
from .experiment import compare_methods, write_history_csv, write_report
from .metrics import best_round
from .simulator import FedSimSupNumpy
from .visualization import plot_client_distributions, plot_history


def _common_config(args: argparse.Namespace, num_clients: int) -> FedSimSupConfig:
    return FedSimSupConfig(
        rounds=args.rounds,
        participation_rate=args.participation_rate,
        supervisor_epochs=args.supervisor_epochs,
        inter_epochs=args.inter_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        c=args.c,
        gamma=args.gamma,
        seed=args.seed,
        eval_every=1,
    ).with_num_clients(num_clients)


def _add_training_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, help="JSON config file (for reproducible defaults)")
    parser.add_argument("--clients", type=int, default=12, help="number of synthetic clients")
    parser.add_argument("--classes", type=int, default=4, help="number of classes")
    parser.add_argument("--samples", type=int, default=160, help="training samples per client")
    parser.add_argument("--test-samples", type=int, default=80, help="test samples per client")
    parser.add_argument("--features", type=int, default=12, help="synthetic feature dimension")
    parser.add_argument("--alpha", type=float, default=0.25, help="Dirichlet concentration")
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--participation-rate", type=float, default=0.2)
    parser.add_argument("--supervisor-epochs", type=int, default=1)
    parser.add_argument("--inter-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.15)
    parser.add_argument("--c", type=float, default=40.0, help="aggregation decay constant C")
    parser.add_argument("--gamma", type=float, default=3 / 7, help="aggregation decay exponent gamma")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("results/demo"))
    parser.add_argument("--plot", action="store_true", help="save matplotlib plots")


def _make_clients(args: argparse.Namespace):
    return make_synthetic_federated(
        num_clients=args.clients,
        num_classes=args.classes,
        samples_per_client=args.samples,
        test_samples_per_client=args.test_samples,
        feature_dim=args.features,
        alpha=args.alpha,
        seed=args.seed,
    )


def run_demo(args: argparse.Namespace) -> int:
    apply_json_config(args)
    clients = _make_clients(args)
    config = _common_config(args, len(clients))
    trainer = FedSimSupNumpy(clients, config=config)
    print(
        f"FedSimSup demo | clients={len(clients)} | rounds={config.rounds} | "
        f"sampled/round={config.clients_per_round}"
    )

    def report(record):
        should_print = (
            record.round == 1
            or record.round == config.rounds
            or record.round % max(1, config.rounds // 10) == 0
        )
        if should_print:
            print(
                f"  round {record.round:>4}/{config.rounds}  "
                f"accuracy={record.weighted_accuracy:.3f}  loss={record.mean_loss:.3f}  "
                f"beta={record.beta:.3f}"
            )

    history = trainer.run(callback=report)
    args.output.mkdir(parents=True, exist_ok=True)
    trainer.save_history(args.output / "fedsimsup_history.json")
    write_history_csv(history, args.output / "fedsimsup_history.csv")
    (args.output / "clients.json").write_text(
        json.dumps(summarize_clients(clients), indent=2) + "\n", encoding="utf-8"
    )
    if args.plot:
        plot_history({"FedSimSup": history}, args.output / "training_curve.png")
        plot_client_distributions(clients, args.output / "client_distributions.png")
    winner = best_round(history)
    print(
        f"Best round: {winner.round} | weighted accuracy={winner.weighted_accuracy:.3f}\n"
        f"Metrics written to {args.output} (no model checkpoints are created)."
    )
    return 0


def run_compare(args: argparse.Namespace) -> int:
    apply_json_config(args)
    clients = _make_clients(args)
    config = _common_config(args, len(clients))
    methods = [item.strip() for item in args.methods.split(",") if item.strip()]
    results = compare_methods(methods, clients, config=config)
    args.output.mkdir(parents=True, exist_ok=True)
    write_report(results, args.output / "comparison.json")
    for method, history in results.items():
        write_history_csv(history, args.output / f"{method.lower()}_history.csv")
    if args.plot:
        plot_history(results, args.output / "comparison_curve.png")
        plot_client_distributions(clients, args.output / "client_distributions.png")
    print(f"Compared {', '.join(methods)}; report written to {args.output / 'comparison.json'}")
    for method, history in results.items():
        winner = best_round(history)
        print(f"  {method:<10} best={winner.weighted_accuracy:.3f} (round {winner.round})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fedsimsup",
        description="Personalized federated learning under local supervision",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    demo = subparsers.add_parser("demo", help="run the NumPy FedSimSup demo")
    _add_training_args(demo)
    demo.set_defaults(handler=run_demo)
    compare = subparsers.add_parser("compare", help="compare FedSimSup with NumPy baselines")
    _add_training_args(compare)
    compare.add_argument(
        "--methods",
        default="Local,FedAvg,FedProx,FedSimSup",
        help="comma-separated methods",
    )
    compare.set_defaults(handler=run_compare)
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_parser()
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    args = parser.parse_args(raw_argv)
    args._provided_options = provided_destinations(raw_argv)
    return int(args.handler(args))
