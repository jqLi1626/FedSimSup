"""JSON presets and command-line overrides for the image experiments."""

import argparse
from pathlib import Path

from fedsimsup.config import FedSimSupConfig
from fedsimsup.config_io import load_json

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def preset(dataset, path=None):
    overrides = load_json(path) if path else {}
    if dataset == "cifar":
        dataset = overrides.get("dataset", "cifar10")
        if dataset not in ("cifar10", "cifar100"):
            raise ValueError("Expected a cifar10 or cifar100 configuration")
    settings = load_json(CONFIGS / f"{dataset}.json")
    if overrides:
        unknown = overrides.keys() - settings.keys()
        if unknown:
            raise ValueError(f"Unknown {dataset} settings: {sorted(unknown)}")
        settings.update(overrides)
    if settings["dataset"] != dataset:
        raise ValueError(f"Expected a {dataset} configuration")
    if dataset == "imagenet" and settings["image_size"] < 16:
        raise ValueError("ImageNet requires image_size >= 16")
    return settings


def training_config(args):
    return FedSimSupConfig(
        rounds=args.rounds,
        num_clients=args.clients,
        participation_rate=args.participation_rate,
        supervisor_epochs=args.supervisor_epochs,
        inter_epochs=args.inter_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        c=args.C,
        gamma=args.gamma,
        seed=args.seed,
        eval_every=args.eval_every,
    )


def parse_image_args(dataset, argv=None, *, prog=None):
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--config", type=Path, help="JSON overrides for the selected dataset")
    cifar = dataset == "cifar"
    if cifar:
        selector.add_argument("--classes", type=int, choices=(10, 100))
    selected, _ = selector.parse_known_args(argv)
    if cifar and selected.classes:
        dataset = f"cifar{selected.classes}"
    defaults = preset(dataset, selected.config)
    dataset = defaults.pop("dataset")
    parser = argparse.ArgumentParser(
        prog=prog, description=f"FedSimSup on {dataset}", parents=[selector], allow_abbrev=False
    )
    root = Path(defaults.pop("outputs"))
    defaults["clients"] = defaults.pop("num_clients")
    if "dirichlet_alpha" in defaults:
        defaults["alpha"] = defaults.pop("dirichlet_alpha")
    parser.add_argument("--data", type=Path, default=Path("data"), required=not cifar)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--eval-every", type=int)
    parser.add_argument("--c", dest="C", type=float)
    parser.add_argument("--gamma", type=float)
    if cifar:
        defaults["classes"] = 10 if dataset == "cifar10" else 100
        categories = (2, 5) if defaults["classes"] == 10 else (5, 20)
        parser.add_argument("--clients", type=int, choices=(50, 100))
        parser.add_argument("--alpha", type=float)
        parser.add_argument("--categories", type=int, choices=categories)
        parser.add_argument("--validation", action="store_true")
        parser.add_argument("--augmentation", choices=("none", "flip", "crop-flip"))
        parser.add_argument(
            "--variant", choices=("fedsimsup", "tcl", "no-similarity", "serial"), default="fedsimsup"
        )
        parser.add_argument("--deit-weights", type=Path, help="Local DeiT-Tiny ImageNet weights for TCL")
    elif dataset == "femnist":
        parser.set_defaults(classes=62, validation=False, dataset="flwrlabs/femnist", split="writer")
    else:
        parser.set_defaults(classes=1000, validation=False, dataset="ILSVRC/imagenet-1k", crop="center")
    parser.set_defaults(**defaults)
    args = parser.parse_args(argv)
    del args.config  # Record effective values, independent of the path to the overrides.
    if cifar:
        if args.augmentation not in ("none", "flip", "crop-flip"):
            parser.error("invalid CIFAR augmentation")
        if args.deit_weights and args.variant != "tcl":
            parser.error("--deit-weights requires --variant tcl")
        if args.categories:
            split = "sparse" if args.categories == categories[0] else "dense"
        else:
            split = f"dir{args.alpha}"
        if args.augmentation != "crop-flip":
            root = root / args.augmentation
        if args.validation:
            root = root / "validation"
        if args.variant != "fedsimsup":
            root = root / args.variant
        name = f"c{args.classes}-n{args.clients}-{split}-s{args.seed}"
    elif dataset == "femnist":
        if not 0 < args.test_fraction < 1:
            parser.error("test_fraction must be in (0, 1)")
        name = f"writer-{args.seed}"
    else:
        if args.augmentation not in ("none", "flip"):
            parser.error("ImageNet requires augmentation none or flip")
        name = f"seed-{args.seed}"
    if args.rounds != 1000:
        root = root / f"rounds-{args.rounds}"
    if (args.C, args.gamma) != (40, 3 / 7):
        root = root / f"C{args.C}-g{args.gamma}"
    args.output = args.output or root / name
    return args
