"""Train FedSimSup on the ILSVRC2012 training and validation sets."""

import numpy as np
import torch

from fedsimsup.partition import paired_partition
from scripts.cifar import train
from scripts.image_config import parse_image_args


def load_split(folder, split, parts, count, side):
    images = torch.empty((count, side, side, 3), dtype=torch.uint8, device="cuda")
    labels = np.empty(count, dtype=np.int64)
    offset = 0
    for i in range(parts):
        with np.load(folder / f"{split}-{i:05d}-of-{parts:05d}.npz") as shard:
            x, y = shard["x"], shard["y"]
            end = offset + len(y)
            if x.shape != (len(y), side, side, 3) or x.dtype != np.uint8:
                raise ValueError(f"invalid image data in {split} shard {i}")
            images[offset:end].copy_(torch.from_numpy(x))
            labels[offset:end] = y
            offset = end
    if offset != count or not np.array_equal(np.unique(labels), np.arange(1000)):
        raise ValueError(f"incomplete {split} split")
    if split == "validation" and not np.all(np.bincount(labels) == 50):
        raise ValueError("expected 50 validation images per class")
    print(split, offset, "images, 1000 classes", flush=True)
    return images.permute(0, 3, 1, 2), labels


def main(args=None):
    args = args or parse_image_args("imagenet")
    data = [
        load_split(args.data, "train", 294, 1281167, args.image_size),
        load_split(args.data, "validation", 14, 50000, args.image_size),
    ]
    tr, te = paired_partition(
        data[0][1],
        data[1][1],
        args.clients,
        alpha=args.alpha,
        seed=args.seed,
        min_train_samples=len(data[0][1]) // (args.clients * 20),
    )
    for parts, (_, labels) in zip((tr, te), data):
        assert np.array_equal(np.sort(np.concatenate(parts)), np.arange(len(labels)))
    train(args, data, tr, te)


if __name__ == "__main__":
    main()
