<div align="center">

# FedSimSup

### Personalized Federated Learning under Local Supervision

<p>
  <a href="https://openaccess.thecvf.com/content/ICCV2025/html/Liu_Personalized_Federated_Learning_under_Local_Supervision_ICCV_2025.html"><img src="https://img.shields.io/badge/ICCV-2025-5b21b6?style=for-the-badge" alt="ICCV 2025"></a>
  <a href="https://github.com/jqLi1626/FedSimSup/actions"><img src="https://img.shields.io/github/actions/workflow/status/jqLi1626/FedSimSup/ci.yml?style=for-the-badge&label=CI" alt="CI status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-0f766e?style=for-the-badge" alt="MIT license"></a>
  <a href="https://github.com/jqLi1626/FedSimSup"><img src="https://img.shields.io/badge/PyTorch-optional-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white" alt="Optional PyTorch backend"></a>
</p>

<p><a href="docs/README.zh-CN.md">中文说明</a> · <a href="docs/training.md">Training</a> · <a href="docs/api.md">Python API</a> · <a href="docs/method.md">Method</a></p>

</div>

FedSimSup is a Python library for simulating personalized federated learning.
Each client trains a private supervisor alongside a model that learns from
other clients. The server uses similarity between label distributions to
update clients that sit out a round.

<p align="center">
  <img src="pipeline.png" alt="Local training and similarity-based model aggregation in FedSimSup" width="100%">
</p>

## Quick start

Run these commands with Python 3.10 or newer. The NumPy demo generates its
own data and runs on CPU.

```bash
git clone https://github.com/jqLi1626/FedSimSup.git
cd FedSimSup
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m fedsimsup demo --rounds 30
```

The demo writes per-round metrics to `results/demo/`. To change the client
population or compare methods on the same synthetic split, run

```bash
python -m fedsimsup demo --config configs/demo.json --clients 20
python -m fedsimsup compare --methods Local,FedAvg,FedProx,FedSimSup --output results/compare
```

For a Python example, see [the minimal NumPy simulation](examples/minimal_numpy.py).

## Train on images

Install the PyTorch dependencies and run a short CIFAR-10 training job.

```bash
python -m pip install -r requirements-torch.txt
python -m scripts.train cifar --rounds 1
```

CIFAR downloads on first use. The runner uses CUDA when available.
FEMNIST and ImageNet require a CUDA GPU and prepared data.

| Dataset | Training command |
| --- | --- |
| CIFAR-10 | `python -m scripts.train cifar` |
| CIFAR-100 | `python -m scripts.train cifar --classes 100` |
| [FEMNIST](docs/training.md#femnist) | `python -m scripts.train femnist --data data/writers.npz` |
| [ImageNet](docs/training.md#imagenet) | `python -m scripts.train imagenet --data data/imagenet/prepared` |

Each dataset has a [JSON preset](configs/). Use `--config` for custom settings
and command-line options for individual overrides. For example, to train
CIFAR-100 with 50 clients and a Dirichlet concentration of 0.5, run

```bash
python -m scripts.train cifar --config configs/cifar100.json --clients 50 --alpha 0.5 --output results/c100
```

Each output directory contains the effective configuration, client split,
per-round metrics and a final summary. In `final.json`, `mean` gives each
client equal weight and `weighted` gives each test image equal weight.
See the [training guide](docs/training.md) for data preparation,
preprocessing and checkpoint handling.

## Compare training options

Use the same client split and seed to compare supervisor architectures,
aggregation rules or decay schedules.

```bash
python -m pip install -r requirements-tcl.txt
python -m scripts.run_studies all --classes 10 --clients 50 --alpha 0.1 --seeds 7 --rounds 2
```

Replace `all` with `supervisors`, `ablations` or `sensitivity` to select one
comparison. Only `supervisors` requires the extra dependencies for
[pretrained DeiT-Tiny](https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k).
The [comparison guide](docs/experiments.md) covers offline weights, full
runs and CSV columns.

## Development

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
python -m ruff check fedsimsup scripts tests examples
```

- [Method](docs/method.md) explains the local updates and server aggregation.
- [Architecture](docs/architecture.md) covers custom datasets and supervisors.
- [Examples](examples/) demonstrate client similarity and model factories.
- [FAQ](docs/faq.md) describes the simulation and its privacy boundaries.

## Citation

```bibtex
@InProceedings{Liu_2025_ICCV,
  author    = {Liu, Qiqi and Li, Jiaqiang and Liu, Yuchen and Jin, Yaochu and
               Lyu, Lingjuan and Wu, Xiaohu and Yu, Han},
  title     = {Personalized Federated Learning under Local Supervision},
  booktitle = {Proceedings of the IEEE/CVF International Conference on
               Computer Vision (ICCV)},
  year      = {2025},
  pages     = {4069--4079}
}
```

[ICCV 2025 paper](https://openaccess.thecvf.com/content/ICCV2025/html/Liu_Personalized_Federated_Learning_under_Local_Supervision_ICCV_2025.html) · [MIT license](LICENSE)
