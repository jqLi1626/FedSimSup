"""FedSimSup and its CIFAR studies on the official train and test splits."""

import json
import time
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from torchvision.datasets import CIFAR10, CIFAR100

from fedsimsup.aggregation import compute_beta
from fedsimsup.config import FedSimSupConfig
from fedsimsup.image_studies import DEIT_MODEL, group_accuracy, lenet, study_models, supervisor_types
from fedsimsup.partition import paired_partition
from fedsimsup.similarity import cosine_similarity_matrix
from scripts.image_config import parse_image_args, training_config


def load_data(root, classes, device):
    dataset = CIFAR10 if classes == 10 else CIFAR100
    splits = []
    for train in (True, False):
        ds = dataset(root, train=train, download=train)
        labels = np.asarray(ds.targets)
        size = 50000 if train else 10000
        assert ds.data.shape == (size, 32, 32, 3)
        assert np.all(np.bincount(labels, minlength=classes) == size // classes)
        images = torch.as_tensor(ds.data, device=device).permute(0, 3, 1, 2).float()
        splits.append((images.div_(127.5).sub_(1), labels))
    return splits


def split_data(data, args):
    (_, train), (_, test) = data
    tr, te = paired_partition(
        train,
        test,
        args.clients,
        alpha=args.alpha,
        categories=args.categories,
        seed=args.seed,
        min_train_samples=len(train) // (args.clients * 20),
    )
    for parts, labels in ((tr, train), (te, test)):
        assert np.array_equal(np.sort(np.concatenate(parts)), np.arange(len(labels)))
    if args.validation:
        # Permutations are local to the training split. Test images are never scored here.
        counts = [max(1, round(len(p) / 10)) for p in tr]
        te = [p[:n] for p, n in zip(tr, counts)]
        tr = [p[n:] for p, n in zip(tr, counts)]
    return tr, te


def mixing(similarity, sizes, selected, step, rounds, c=40.0, gamma=3 / 7):
    if similarity is None:
        # Use a direct sample-weighted average of uploads for inactive clients.
        alpha = np.ones(len(sizes))
        alpha[selected] = 0
        weights = sizes[selected] / sizes[selected].sum()
        return alpha, np.broadcast_to(weights, (len(sizes), len(selected))).copy()
    scores = similarity[:, selected]
    sums = scores.sum(1, keepdims=True)
    weights = np.divide(scores, sums, out=np.full_like(scores, 1 / len(selected)), where=sums > 0)
    volume = sizes[selected].sum()
    alpha = compute_beta(step, rounds, c, gamma) * volume / (volume + len(selected) * sizes)
    alpha[selected] = 0
    return alpha, weights


def augment_batch(x, mode):
    """Apply the same transformed view to both branches, independently per image."""
    if mode == "none":
        return x
    size = x.size(0)
    if mode == "crop-flip":
        padded = nn.functional.pad(x, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(9, (2, size, 1, 1), device=x.device)
        axis = torch.arange(32, device=x.device)
        positions = (offsets[0] + axis[:, None]) * 40 + offsets[1] + axis
        x = padded.flatten(2).gather(2, positions.view(size, 1, -1).expand(-1, 3, -1)).view_as(x)
    flip = torch.rand(size, 1, 1, 1, device=x.device) < 0.5
    return torch.where(flip, x.flip(-1), x)


class LocalSGD:
    """Replay a batch with fixed buffer addresses. Each client retains both parameter vectors."""

    def __init__(self, x, y, model, supervisor, device, augmentation="none", config=None, serial=False):
        self.config = config or FedSimSupConfig(supervisor_epochs=2, inter_epochs=2, learning_rate=0.1)
        self.serial = serial
        self.augmentation = augmentation
        self.x = x
        self.y = torch.as_tensor(y, device=device)
        self.indices = torch.zeros(self.config.batch_size, dtype=torch.long, device=device)
        self.nets = [model, supervisor]
        self.vectors = []
        for net in self.nets:
            flat = parameters_to_vector(net.parameters()).detach()
            vector_to_parameters(flat, net.parameters())
            self.vectors.append(flat)
        self.graphs = []
        if device == "cuda":
            saved = [v.clone() for v in self.vectors]
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for target in (1, 0):
                    for _ in range(3):
                        self.step(target)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        self.step(target)
                    self.graphs.append(graph)
            torch.cuda.current_stream().wait_stream(stream)
            for v, initial in zip(self.vectors, saved):
                v.copy_(initial)

    def logits(self, x, target=None):
        model, private = self.nets
        if self.serial:
            if target == 1:
                with torch.no_grad():
                    features = model(x)
                return private(features)
            return private(model(x))
        if target is None:
            return model(x) + private(x)
        with torch.no_grad():
            fixed = self.nets[1 - target](x)
        return self.nets[target](x) + fixed

    def step(self, target):
        active = self.nets[target]
        x = self.x.index_select(0, self.indices.clamp_min(0))
        if x.dtype == torch.uint8:
            x = x.float().div_(127.5).sub_(1)
        x = augment_batch(x, self.augmentation)
        labels = self.y[self.indices].masked_fill(self.indices < 0, -100)
        loss = nn.functional.cross_entropy(self.logits(x, target), labels)
        params = list(active.parameters())
        grads = torch.autograd.grad(loss, params)
        with torch.no_grad():
            grad = torch.cat([g.flatten() for g in grads])
            scale = (5 / (grad.norm() + 1e-6)).clamp_max(1)
            self.vectors[target].add_(grad * scale, alpha=-self.config.learning_rate)

    def train(self, indices, rng):
        size = self.config.batch_size
        batches = (len(indices) + size - 1) // size
        for stage, epochs in enumerate((self.config.supervisor_epochs, self.config.inter_epochs)):
            order = np.full((epochs, batches * size), -1, dtype=np.int64)
            for epoch in order:
                epoch[: len(indices)] = rng.permutation(indices)
            plan = torch.as_tensor(order.reshape(-1, size), device=self.x.device)
            for batch in plan.unbind():
                self.indices.copy_(batch)
                if self.graphs:
                    self.graphs[stage].replay()
                else:
                    self.step(1 - stage)


@torch.no_grad()
def evaluate(engines, banks, test, names):
    correct, counts = [], []
    loss = torch.zeros((), device=engines[0].x.device)
    for i, (x, y) in enumerate(test):
        engine = engines[i]
        for v, bank in zip(engine.vectors, banks):
            v.copy_(bank[i])
        logits = engine.logits(x)
        loss += nn.functional.cross_entropy(logits, y, reduction="sum")
        correct.append((logits.argmax(1) == y).sum())
        counts.append(len(y))
    scores = torch.stack(correct).cpu().numpy()
    loss = loss.item() / sum(counts)
    if not np.isfinite(loss):
        raise FloatingPointError("non-finite evaluation loss")
    metrics = dict(
        mean=float(np.mean(scores / counts)),
        weighted=float(scores.sum() / sum(counts)),
        loss=loss,
        correct=scores.tolist(),
    )
    if "T" in names:
        metrics["groups"] = group_accuracy(names, scores / counts)
    return metrics


def run(args, data):
    train(args, data, *split_data(data, args))


def train(args, data, tr, te):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    config = training_config(args)
    participants = config.clients_per_round
    variant = getattr(args, "variant", "fedsimsup")
    device = data[0][0].device.type
    x, y = data[0]
    tx, ty = data[0 if args.validation else 1]
    if tx.dtype == torch.uint8:
        tx = tx.float().div_(127.5).sub_(1)
    test = [(tx[torch.as_tensor(p, device=device)], torch.as_tensor(ty[p], device=device)) for p in te]
    sizes = np.array(list(map(len, tr)))
    hist = np.stack([np.bincount(y[p], minlength=args.classes) for p in tr])
    sim = None if variant == "no-similarity" else cosine_similarity_matrix(hist / sizes[:, None])
    torch.manual_seed(args.seed)
    model = lenet(args.classes, (32, 64, 512), x.shape[1], x.shape[-1])
    supervisor = lenet(args.classes, (13, 26, 208), x.shape[1], x.shape[-1])
    private = {"L": supervisor}
    if variant in ("tcl", "serial"):
        model, private = study_models(args, model, supervisor)
    names = (
        supervisor_types(args.clients, args.seed)
        if variant == "tcl"
        else [next(iter(private))] * args.clients
    )
    augmentation = getattr(args, "augmentation", "none")
    # Each CUDA graph has its own fixed-address buffers. Only theta is exchanged.
    engines_by_name = {
        key: LocalSGD(
            x,
            y,
            deepcopy(model).to(device),
            branch.to(device),
            device,
            augmentation,
            config,
            serial=variant == "serial",
        )
        for key, branch in private.items()
    }
    engines = [engines_by_name[key] for key in names]
    shared = engines[0].vectors[0].repeat(args.clients, 1)
    if variant == "tcl":
        personal = [engine.vectors[1].clone() for engine in engines]
    else:
        personal = engines[0].vectors[1].repeat(args.clients, 1)
    banks = [shared, personal]
    meta = dict(
        vars(args),
        participants=participants,
        train_counts=sizes.tolist(),
        test_counts=list(map(len, te)),
        parameters=[shared.shape[1], personal[0].numel()] if variant != "tcl" else [shared.shape[1]],
        torch_version=torch.__version__,
        hardware=torch.cuda.get_device_name() if device == "cuda" else "cpu",
    )
    if variant == "tcl":
        meta.update(
            supervisors=names,
            transformer=DEIT_MODEL,
            private_parameters={k: e.vectors[1].numel() for k, e in engines_by_name.items()},
        )
    settings = json.dumps(meta, default=str, indent=2)
    config_file = out / "config.json"
    if config_file.exists() and config_file.read_text() != settings:
        raise ValueError(f"incompatible run in {out}")
    if (out / "final.json").is_file():
        print(f"Already completed {out}")
        return
    config_file.write_text(settings)
    np.savez(out / "split.npz", train=np.concatenate(tr), test=np.concatenate(te), train_hist=hist)
    print(out, meta["hardware"], meta["parameters"], "train", sizes.sum(), "eval", sum(map(len, te)))
    start = time.monotonic()
    checkpoint = out / "latest.pt"
    first = 1
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        first = state["round"] + 1
        banks = state["banks"]
        if augmentation != "none":
            if device == "cuda":
                torch.cuda.set_rng_state(state["rng"].cpu())
            else:
                torch.set_rng_state(state["rng"].cpu())
    if first > 1:
        print("resuming at", first)
    theta = banks[0]
    # Restart the metrics stream at the same round as the parameter banks.
    with (out / "metrics.jsonl").open("a+") as log:
        log.seek(0)
        for step in range(1, first):
            if step in (1, 10) or step % config.eval_every == 0:
                if json.loads(log.readline())["round"] != step:
                    raise ValueError(f"Metrics disagree with checkpoint in {out}")
        log.truncate(log.tell())
        for step in range(first, args.rounds + 1):
            # Separate sampling and minibatch streams make restart independent of earlier epochs.
            sampling = np.random.default_rng([args.seed, step, 0])
            rng = np.random.default_rng([args.seed, step, 1])
            selected = sampling.choice(args.clients, participants, replace=False)
            for i in selected:
                engine = engines[i]
                for v, bank in zip(engine.vectors, banks):
                    v.copy_(bank[i])
                engine.train(tr[i], rng)
                for v, bank in zip(engine.vectors, banks):
                    bank[i].copy_(v)
            alpha, weights = mixing(sim, sizes, selected, step, args.rounds, config.c, config.gamma)
            a = torch.as_tensor(alpha[:, None], dtype=theta.dtype, device=device)
            w = torch.as_tensor(weights, dtype=theta.dtype, device=device)
            peers = theta.index_select(0, torch.as_tensor(selected, device=device))
            theta.lerp_(w @ peers, a)
            if step in (1, 10, args.rounds) or step % config.eval_every == 0:
                metrics = evaluate(engines, banks, test, names)
                row = dict(round=step, seconds=round(time.monotonic() - start, 2), **metrics)
                print(json.dumps(row), file=log, flush=True)
                print(
                    step,
                    "mean %.4f weighted %.4f loss %.3f"
                    % (metrics["mean"], metrics["weighted"], metrics["loss"]),
                    row["seconds"],
                )
            if step % 250 == 0 and step < args.rounds:
                tmp = out / "saving.pt"
                state = dict(round=step, banks=banks)
                if augmentation != "none":
                    state["rng"] = torch.cuda.get_rng_state() if device == "cuda" else torch.get_rng_state()
                torch.save(state, tmp)
                tmp.replace(checkpoint)
    final = out / "final.tmp"
    final.write_text(json.dumps(row, indent=2))
    final.replace(out / "final.json")
    if checkpoint.exists():
        checkpoint.unlink()


def parse_args(argv=None):
    return parse_image_args("cifar", argv)


def main(args=None):
    args = args or parse_args()
    run(args, load_data(args.data, args.classes, "cuda" if torch.cuda.is_available() else "cpu"))


if __name__ == "__main__":
    main()
