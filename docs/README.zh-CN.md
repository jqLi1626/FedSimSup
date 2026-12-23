# FedSimSup

FedSimSup 是一个个性化联邦学习模拟库。每个客户端同时训练私有监督模型和参与聚合的互学习模型。服务器根据标签分布的相似度，为本轮未参与训练的客户端更新互学习模型。

[训练指南](training.md) · [Python API](api.md) · [方法说明](method.md) · [示例](../examples/)

## 快速开始

使用 Python 3.10 或更高版本。NumPy 示例在 CPU 上生成数据并训练，无需下载数据集。

```bash
git clone https://github.com/jqLi1626/FedSimSup.git
cd FedSimSup
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m fedsimsup demo --rounds 30
```

默认输出目录为 `results/demo/`。以下命令可以调整客户端数量，也可以在同一份模拟数据上比较多种方法。

```bash
python -m fedsimsup demo --config configs/demo.json --clients 20
python -m fedsimsup compare --methods Local,FedAvg,FedProx,FedSimSup --output results/compare
```

## 图像训练

```bash
python -m pip install -r requirements-torch.txt
python -m scripts.train cifar --rounds 1
```

CIFAR 首次运行时自动下载，优先使用 CUDA。FEMNIST 和 ImageNet 需要 CUDA GPU，请先按[训练指南](training.md)准备数据。

| 数据集 | 训练命令 |
| --- | --- |
| CIFAR-10 | `python -m scripts.train cifar` |
| CIFAR-100 | `python -m scripts.train cifar --classes 100` |
| [FEMNIST](training.md#femnist) | `python -m scripts.train femnist --data data/writers.npz` |
| [ImageNet](training.md#imagenet) | `python -m scripts.train imagenet --data data/imagenet/prepared` |

各数据集的默认参数位于 [configs](../configs/)。`--config` 可指定完整或部分 JSON 配置，命令行显式参数优先。例如，以下命令将 CIFAR-100 按 Dir(0.5) 分配给 50 个客户端。

```bash
python -m scripts.train cifar --config configs/cifar100.json --clients 50 --alpha 0.5 --output results/c100
```

运行目录包含生效配置、客户端划分、逐轮指标和末轮汇总。`final.json` 中的 `mean` 按客户端等权平均，`weighted` 按测试样本数加权平均。

## 模型与参数比较

```bash
python -m pip install -r requirements-tcl.txt
python -m scripts.run_studies all --classes 10 --clients 50 --alpha 0.1 --seeds 7 --rounds 2
```

将 `all` 换成以下名称可以单独运行一项比较。

- `supervisors` 为不同客户端分配 Transformer、CNN 或 LeNet。Transformer 使用 [DeiT-Tiny 的公开 ImageNet 权重](https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k)。
- `ablations` 比较默认方法、去除相似度聚合和串行结构。
- `sensitivity` 比较四组 C 和 γ，导出逐轮指标。

离线权重、批量运行和 CSV 字段说明见[比较指南](experiments.md)。

## 开发

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
python -m ruff check fedsimsup scripts tests examples
```

[扩展数据集与模型](architecture.md) · [常见问题](faq.md) · [论文与引用](../README.md#citation) · [MIT 许可证](../LICENSE)
