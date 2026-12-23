"""Train FedSimSup with one client per writer in Flower FEMNIST."""

import numpy as np
import torch

from scripts.cifar import train
from scripts.image_config import parse_image_args


def split_writers(writers, seed, test_fraction=0.2):
    rng = np.random.default_rng(seed)
    groups = np.split(np.argsort(writers, kind="stable"), np.cumsum(np.bincount(writers))[:-1])
    tr, te = [], []
    for group in groups:
        if len(group) < 2:
            raise ValueError("Each writer must have at least two images")
        idx = rng.permutation(group)
        count = min(len(group) - 1, max(1, round(test_fraction * len(group))))
        te.append(idx[:count])
        tr.append(idx[count:])
    return tr, te


def main(args=None):
    args = args or parse_image_args("femnist")
    with np.load(args.data) as raw:
        labels, writers = raw["labels"], raw["wid"]
        assert len(labels) == len(writers) == 814277
        assert len(np.unique(writers)) == args.clients and len(np.unique(labels)) == args.classes
        tr, te = split_writers(writers, args.seed, args.test_fraction)
        assert np.array_equal(np.sort(np.concatenate(tr + te)), np.arange(len(labels)))
        assert all(
            (writers[a] == i).all() and (writers[b] == i).all() for i, (a, b) in enumerate(zip(tr, te))
        )
        images = torch.as_tensor(raw["images"], device="cuda").unsqueeze(1).float()
    # Invert the white background to use the usual zero background for handwriting.
    images.neg_().div_(255).add_(1)
    data = [(images, labels), (images, labels)]
    train(args, data, tr, te)


if __name__ == "__main__":
    main()
