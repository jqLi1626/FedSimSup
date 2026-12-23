"""Compare CIFAR supervisors, aggregation strategies and decay schedules."""

import argparse
import csv
import json
import statistics
from itertools import product
from pathlib import Path

from scripts.image_config import parse_image_args

SCHEDULES = [(10, 1 / 3), (20, 2 / 5), (40, 2 / 5), (40, 3 / 7)]
REFERENCE = ("fedsimsup", *SCHEDULES[-1])


def variants(study):
    yield REFERENCE
    if study in ("all", "supervisors"):
        yield "tcl", *SCHEDULES[-1]
    if study in ("all", "ablations"):
        for name in ("no-similarity", "serial"):
            yield name, *SCHEDULES[-1]
    if study in ("all", "sensitivity"):
        for c, gamma in SCHEDULES[:-1]:
            yield "fedsimsup", c, gamma


def experiment(options, classes, clients, alpha, seed, variant):
    name, c, gamma = variant
    folder = options.output / f"rounds-{options.rounds}" / f"c{classes}-n{clients}-dir{alpha}-s{seed}"
    folder = folder / f"{name}-C{c}-g{gamma}"
    args = [
        "--classes",
        classes,
        "--clients",
        clients,
        "--alpha",
        alpha,
        "--seed",
        seed,
        "--variant",
        name,
        "--c",
        c,
        "--gamma",
        gamma,
        "--rounds",
        options.rounds,
        "--data",
        options.data,
        "--output",
        folder,
        "--eval-every",
        1,
    ]
    if name == "tcl" and options.deit_weights:
        args.extend(["--deit-weights", options.deit_weights])
    return parse_image_args("cifar", list(map(str, args)))


def read_scores(folder, rounds):
    final = json.loads((folder / "final.json").read_text())
    scores = {}
    with (folder / "metrics.jsonl").open() as f:
        for t, line in enumerate(f, start=1):
            row = json.loads(line)
            if row["round"] != t:
                raise ValueError(f"Expected one score for every round in {folder}")
            scores[t] = row["mean"]
    if len(scores) != rounds or final["round"] != rounds or final["mean"] != scores[rounds]:
        raise ValueError(f"Expected one score for every round in {folder}")
    return final, scores


def summary(values):
    if None in values:
        return [None, None]
    return [statistics.mean(values), statistics.stdev(values) if len(values) > 1 else None]


def summarize(rows, key, runs, rounds):
    classes, clients, alpha = key
    threshold = 0.6 if classes == 10 else 0.2
    for (name, c, gamma), trials in runs.items():
        finals, curves = zip(*trials)
        scores = [x["mean"] for x in finals]
        common = [classes, clients, alpha, len(scores)]
        if "supervisors" in rows and name == "tcl":
            for label in ["T", "C", "L", "TCL"]:
                values = scores if label == "TCL" else [x["groups"][label] for x in finals]
                rows["supervisors"].append([*common, label, *summary(values)])
        if "supervisors" in rows and (name, c, gamma) == REFERENCE:
            rows["supervisors"].append([*common, name, *summary(scores)])
        if "ablations" in rows and (
            name == "no-similarity" or name == "serial" or (name, c, gamma) == REFERENCE
        ):
            hits = [
                next((t for t in range(1, rounds + 1) if curve[t] >= threshold), None) for curve in curves
            ]
            rows["ablations"].append(
                [*common, name, *summary(scores), threshold, sum(t is not None for t in hits), *summary(hits)]
            )
        if "sensitivity" in rows and name == "fedsimsup":
            for t in range(1, rounds + 1):
                rows["sensitivity"].append([*common, c, gamma, t, *summary([curve[t] for curve in curves])])


HEADERS = {
    "supervisors": ["group", "accuracy", "sd"],
    "ablations": ["variant", "accuracy", "sd", "threshold", "seeds_reached", "first_round", "round_sd"],
    "sensitivity": ["C", "gamma", "round", "accuracy", "sd"],
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    aliases = {"table4": "supervisors", "table5": "ablations", "figure9": "sensitivity"}
    parser.add_argument("study", type=lambda name: aliases.get(name, name), choices=("all", *HEADERS))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/studies"))
    parser.add_argument("--rounds", type=int, default=1000)
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 8, 9])
    parser.add_argument("--classes", type=int, choices=(10, 100))
    parser.add_argument("--clients", type=int, choices=(50, 100))
    parser.add_argument("--alpha", type=float, choices=(0.1, 0.5))
    parser.add_argument("--deit-weights", type=Path)
    args = parser.parse_args(argv)
    if args.rounds < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive rounds and distinct seeds")
    return args


def main():
    import torch

    from scripts.cifar import load_data, run

    opts = parse_args()
    # Identical schedules should agree until their decay thresholds diverge.
    torch.backends.cudnn.deterministic = True
    rows = {name: [] for name in HEADERS if opts.study in (name, "all")}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for k in [opts.classes] if opts.classes else [10, 100]:
        data = load_data(opts.data, k, device)
        for n, a in product(
            [opts.clients] if opts.clients else [100, 50], [opts.alpha] if opts.alpha else [0.1, 0.5]
        ):
            runs = {}
            for variant in variants(opts.study):
                trials = []
                for seed in opts.seeds:
                    args = experiment(opts, k, n, a, seed, variant)
                    run(args, data)
                    trials.append(read_scores(args.output, opts.rounds))
                runs[variant] = trials
            summarize(rows, (k, n, a), runs, opts.rounds)
        del data
    dest = opts.output / f"rounds-{opts.rounds}"
    for name, records in rows.items():
        with (dest / f"{name}.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["classes", "clients", "alpha", "seeds", *HEADERS[name]])
            writer.writerows(records)
        print(dest / f"{name}.csv")


if __name__ == "__main__":
    main()
