"""Train FedSimSup on an image dataset."""

import argparse
import sys

from scripts.image_config import parse_image_args


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__, usage="%(prog)s DATASET [options]")
    parser.add_argument(
        "dataset", choices=("cifar", "femnist", "imagenet"), help="use DATASET --help for options"
    )
    dataset = parser.parse_args(argv[:1]).dataset
    args = parse_image_args(dataset, argv[1:], prog=f"{parser.prog} {dataset}")
    if dataset == "cifar":
        from scripts.cifar import main as train
    elif dataset == "femnist":
        from scripts.femnist import main as train
    else:
        from scripts.imagenet import main as train

    train(args)


if __name__ == "__main__":
    main()
