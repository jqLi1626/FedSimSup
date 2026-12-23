#!/usr/bin/env bash
# Train across the CIFAR Dirichlet and label-count grids.
set -euo pipefail
cd "$(dirname "$0")/.."
for classes in 10 100; do
  categories=(2 5)
  if [[ $classes == 100 ]]; then categories=(5 20); fi
  for clients in 100 50; do
    for seed in 7 8 9; do
      args=(--classes "$classes" --clients "$clients" --seed "$seed")
      for alpha in 0.1 0.5; do
        python -m scripts.train cifar "${args[@]}" --alpha "$alpha"
      done
      for count in "${categories[@]}"; do
        python -m scripts.train cifar "${args[@]}" --categories "$count"
      done
    done
  done
done
python -m scripts.report_cifar results/cifar | tee results/cifar/summary.csv
