"""Summarize round 1000 for each predefined CIFAR setting, retaining both accuracy definitions."""

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

REFERENCE = {
    # (classes, split): (100 clients, 50 clients) from Tables 2 and 3
    (10, "dir0.1"): (0.892, 0.882),
    (10, "dir0.5"): (0.725, 0.736),
    (100, "dir0.1"): (0.503, 0.546),
    (100, "dir0.5"): (0.331, 0.385),
    (10, "sparse"): (0.866, 0.877),
    (10, "dense"): (0.757, 0.757),
    (100, "sparse"): (0.637, 0.652),
    (100, "dense"): (0.464, 0.480),
}


def report(root):
    writer = csv.writer(sys.stdout)
    writer.writerow(
        [
            "classes",
            "clients",
            "split",
            "paper",
            "seed7",
            "seed8",
            "seed9",
            "mean",
            "sample_sd",
            "weighted_mean",
            "delta_pp",
        ]
    )
    for (k, split), targets in REFERENCE.items():
        categories = {"sparse": 2 if k == 10 else 5, "dense": 5 if k == 10 else 20}.get(split)
        for n, target in zip((100, 50), targets):
            scores, weighted = [], []
            for seed in (7, 8, 9):
                path = root / f"c{k}-n{n}-{split}-s{seed}"
                if not (path / "final.json").exists():
                    scores.append("")
                    continue
                cfg = json.loads((path / "config.json").read_text())
                result = json.loads((path / "final.json").read_text())
                assert cfg["seed"] == seed and cfg["classes"] == k and cfg["clients"] == n
                assert not cfg["validation"] and cfg["rounds"] == result["round"] == 1000
                assert cfg["categories"] == categories and (categories or cfg["alpha"] == float(split[3:]))
                counts = cfg["test_counts"]
                hits = result["correct"]
                assert len(counts) == len(hits) == n and sum(counts) == 10000
                assert sum(cfg["train_counts"]) == 50000 and all(0 <= a <= b for a, b in zip(hits, counts))
                mean = statistics.mean(a / b for a, b in zip(hits, counts))
                assert abs(mean - result["mean"]) < 1e-8
                assert abs(sum(hits) / sum(counts) - result["weighted"]) < 1e-8
                scores.append(mean)
                weighted.append(result["weighted"])
            summary = [""] * 4
            if len(weighted) == 3:
                avg = statistics.mean(scores)
                summary = [avg, statistics.stdev(scores), statistics.mean(weighted), (avg - target) * 100]
            writer.writerow(
                [k, n, split if categories is None else f"labels{categories}", target, *scores, *summary]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    report(parser.parse_args().runs)
