# Compare CIFAR training options

Run from the repository root. Install the dependencies for heterogeneous
supervisors to run all three comparisons together.

```bash
python -m pip install -r requirements-tcl.txt
python -m scripts.run_studies all
```

For a quick check of all seven training settings on one split, run

```bash
python -m scripts.run_studies all --classes 10 --clients 50 --alpha 0.1 --seeds 7 --rounds 2
```

The full grid combines CIFAR-10 and CIFAR-100, 50 and 100 clients, and
Dirichlet concentrations 0.1 and 0.5. Each split uses seeds 7, 8 and 9.
The three studies share the standard FedSimSup control, yielding 168 unique
1,000-round runs. Use `--data` to select the CIFAR directory. Repeating a
command reuses completed runs and resumes from the latest 250-round checkpoint.

The grid uses the [CIFAR training presets](training.md#cifar-training-grid)
and sets the split, seed, schedule, round count and output directory for
each run. It evaluates every round and enables deterministic cuDNN kernels.
For a fixed split and seed, all variants use the same training and test
indices, participant sequence and minibatch order.

## Heterogeneous supervisors

```bash
python -m scripts.run_studies supervisors
```

Each client draws one supervisor with equal probability and keeps it for
the entire run. The draw is repeated if a group is empty. All clients use
the same inter-learning architecture. Only the inter-learning parameters
are aggregated.

| Group | Private supervisor |
| --- | --- |
| T | [DeiT-Tiny pretrained on ImageNet-1k](https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k) |
| C | Small CNN with 2 and 4 convolutional channels and average pooling |
| L | The standard LeNet supervisor with widths 13, 26 and 208 |

The Transformer uses the public `timm` checkpoint
`deit_tiny_patch16_224.fb_in1k`. The loader applies its input normalization,
resizes the positional grid to 2×2 patches for 32×32 images, replaces the classifier
and fine-tunes the entire model locally. For offline use, download
[model.safetensors](https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k/resolve/main/model.safetensors)
and append `--deit-weights /path/to/model.safetensors` to the command.

In `supervisors.csv`, T, C and L are subgroup means within the same mixed run.
TCL averages over all clients, giving each client one vote regardless of
group size. The `fedsimsup` row comes from the homogeneous control.
Each mixed run records client assignments and parameter counts in `config.json`.

## Aggregation and architecture ablations

Ablations and schedule comparisons require only `requirements-torch.txt`.

```bash
python -m scripts.run_studies ablations
```

- `fedsimsup` uses parallel local supervision and similarity-based interpolation.
- `no-similarity` replaces Eq. (7) for inactive clients with the average of
  participating inter-learning models weighted by training sample count.
  Participants retain their local updates.
- `serial` widens the LeNet hidden layer to match the total parameter count
  of the two parallel models as closely as whole units allow. Each client
  trains its private classifier with the backbone frozen and then trains
  the backbone with the classifier frozen. Only the backbone is exchanged.

In `ablations.csv`, `accuracy` is the final client mean. For each seed,
`first_round` measures the first communication round reaching at least 0.60
on CIFAR-10 or 0.20 on CIFAR-100. The CSV reports the mean and sample
standard deviation of those rounds. If a seed misses the threshold,
both round statistics remain blank and `seeds_reached` gives the count.

## Sensitivity to C and γ

```bash
python -m scripts.run_studies sensitivity
```

The four pairs are (10, 1/3), (20, 2/5), (40, 2/5) and (40, 3/7).
The last pair is the shared control. The runner writes one row per split,
schedule and round to `sensitivity.csv`. A two-round check exercises the code
before any of the schedules start decaying. Use the full 1,000 rounds for
the comparison.

## Reading the output

The default directory is `results/studies/rounds-1000/`. Each CSV summarizes
the current selection. Use separate `--output` roots to keep summaries for
different subsets. Accuracy is a fraction. The runner averages client
accuracies within each seed, then reports the mean and sample standard
deviation across seeds. A single seed leaves the standard deviation blank.
The per-run directories retain `config.json`, `split.npz`, `metrics.jsonl`
and `final.json` for independent checks.
