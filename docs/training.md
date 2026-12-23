# Training guide

## CPU setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

The synthetic demo generates data locally and runs on CPU.

```bash
python -m fedsimsup demo --rounds 30 --plot
```

The command writes only metrics and plots under `results/demo/`. Git ignores this folder.

## Compare methods on synthetic data

```bash
python -m fedsimsup compare \
  --clients 12 --classes 4 --rounds 30 \
  --methods Local,FedAvg,FedProx,FedSimSup \
  --output results/compare --plot
```

The report contains per-round accuracy, loss, `alpha`, and `beta`, plus a
CSV for each method.  All methods use the same generated clients and seed.

## CIFAR-10 and CIFAR-100

From the repository root, install the PyTorch dependencies and run one preset.

```bash
python -m pip install -r requirements-torch.txt
python -m scripts.train cifar
python -m scripts.train cifar --classes 100
```

The runner selects `configs/cifar10.json` or `configs/cifar100.json` and
downloads the dataset to `data/` if needed. For offline use, put the extracted
`cifar-10-batches-py` and `cifar-100-python` folders under `data/`, or pass
their parent with `--data`. Use `--rounds 1` to check the environment. Short
runs are stored separately from 1,000-round experiments.

## Configure image training

The CIFAR, FEMNIST and ImageNet runners read their dataset presets in
`configs/`. Pass a full preset or a partial JSON object with `--config`.
Explicit command-line options take precedence. For example, the following
command selects CIFAR-100 and overrides the number of rounds.

```bash
python -m scripts.train cifar --config configs/cifar100.json --rounds 1
```

Use the JSON fields `participation_rate`, `batch_size`, `learning_rate`,
`supervisor_epochs`, `inter_epochs`, `C`, `gamma` and `eval_every` to control
training. Each run records its effective settings in `config.json`. Use
a distinct `--output` directory when changing settings. For FEMNIST,
`num_clients` must match the writer count and `test_fraction` controls
each writer's holdout. For ImageNet, use the same `image_size` in
preparation and training by passing the same `--config` to both commands.
Use a fresh shard directory when changing the resolution.

The CIFAR runner selects CUDA when available and otherwise uses the CPU.
The FEMNIST and ImageNet runners require a CUDA GPU. Both load the full
image arrays and the per-client model parameters into GPU memory.

## Run the tests

```bash
python -m pytest
python -m compileall -q fedsimsup scripts
```

The tests cover conservation of partitions, cosine similarity edge cases,
the coefficient equations, deterministic rounds, gradient training, and
comparison report generation.

## CIFAR training grid

Run all 16 FedSimSup settings for seeds 7, 8 and 9 with one command.

```bash
bash scripts/run_cifar_tables.sh
```

The runner records client indices, per-client sample counts, configurations
and evaluation scores. Every 250 rounds it saves a temporary checkpoint.
Repeating the command resumes interrupted runs and skips completed runs.
The final summary is written to `results/cifar/summary.csv`. To rebuild the
summary, run `python -m scripts.report_cifar results/cifar`.

To run individual settings, use `--classes 10` or `--classes 100`,
`--clients 50` or `--clients 100`, and `--seed`. For Dirichlet splits, use
`--alpha 0.1` or `--alpha 0.5`. For label-count splits, use `--categories` with
2 or 5 for CIFAR-10 and 5 or 20 for CIFAR-100. The report checks all
10,000 test predictions by client count. It gives the arithmetic mean of
client accuracies at round 1,000, the pooled accuracy, the sample standard
deviation across seeds and the signed difference from the paper in percentage
points.

The default configuration uses two supervisor epochs and two
inter-learning epochs per selected client, 10% participation, SGD with
learning rate 0.1, batch size 32, C = 40 and γ = 3/7.

- The official train and test sets share the same per-class client fractions.
  The Dirichlet split prioritizes clients below the mean training size and
  retries until each client has at least 5% of the mean training count
  (rounded down) and a nonempty test set. Only training labels inform similarity.
- Both branches use two 5×5 convolutions with ReLU and max pooling and two
  linear layers. Widths are 32/64/512 and 13/26/208. Clients share initial
  weights. SGD clips the gradient norm at 5 with no momentum or weight decay.
- CIFAR images are scaled to [-1, 1]. The `crop-flip` preset uses four pixels
  of reflection padding per side, a random 32×32 crop and a horizontal flip
  with probability 0.5. Both branches receive the same view. Evaluation
  uses only pixel scaling.
- When all peer similarities vanish, each peer receives equal weight.
  The loss excludes padding in the final minibatch.

See [CIFAR comparisons](experiments.md) for heterogeneous supervisors,
aggregation variants and decay schedules.

## FEMNIST

The [Flower release](https://huggingface.co/datasets/flwrlabs/femnist) has
814,277 characters from 3,597 writers. Each writer forms one client. The
loader validates those counts, so use the Flower release when preparing
the input. The [dataset notes](paper-summary.md#datasets) describe the
difference between FEMNIST releases.

Save the release's training parquet file as `data/femnist-flwr.parquet`.
Install the preprocessing dependencies with `python -m pip install pyarrow==23.0.1 pillow`. The following commands decode the images
once and run the experiment on one visible GPU.

```bash
python -m scripts.prepare_femnist
python -m scripts.train femnist --data data/writers.npz --seed 7 \
  --output results/femnist/writer-7
```

Repeat with seeds 8 and 9 and distinct output directories. Each writer keeps
80% of their images for training and 20% for evaluation, rounded to whole
examples. The input is grayscale with a zero background. Each round selects
36 writers, rounding 1% of 3,597 up to the nearest integer.

## ImageNet

Use the training and validation splits of
[ILSVRC/imagenet-1k on ModelScope](https://modelscope.cn/datasets/ILSVRC/imagenet-1k/files)
under the dataset access terms. Put the 294 training and 14 validation
parquet files in one directory. Install the preprocessing dependencies with
`python -m pip install pyarrow==23.0.1 pillow`. Each RGB image is center-cropped to a square and resized to
64×64 with bilinear resampling. This step stores unscaled bytes.

```bash
python -m scripts.prepare_ilsvrc --raw data/imagenet/raw --output data/imagenet/prepared
python -m scripts.train imagenet --data data/imagenet/prepared --seed 7 \
  --output results/imagenet/seed-7
```

The runner checks all 1,281,167 training images and 50,000 validation images
across 1,000 classes. It uses 100 clients, Dirichlet concentration 0.1 and
10 participants per round. The allocation follows the CIFAR procedure with
validation images reserved for evaluation. The convolutional widths are
unchanged and the first linear layer accepts the larger spatial output.
Training uses a random horizontal flip with probability 0.5. Both splits
are scaled to [-1, 1]. No horizontal flip is used in evaluation.
