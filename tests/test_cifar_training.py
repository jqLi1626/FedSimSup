"""Check the two-stage accelerated update against ordinary minibatch SGD."""

from copy import deepcopy

import numpy as np
import pytest

from fedsimsup.aggregation import compute_alpha
from fedsimsup.partition import paired_partition


def test_paired_partition():
    for k, n, categories in [(10, 100, None), (10, 50, 2), (100, 50, 5), (100, 100, 20)]:
        train = np.repeat(np.arange(k), 50000 // k)
        test = np.repeat(np.arange(k), 10000 // k)
        a, b = paired_partition(train, test, n, categories=categories, min_train_samples=25)
        for parts, labels in ((a, train), (b, test)):
            np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(len(labels)))
        for left, right in zip(a, b):
            x = np.bincount(train[left], minlength=k)
            y = np.bincount(test[right], minlength=k)
            assert len(left) >= 25 and len(right) >= 1
            assert np.max(abs(x / 5 - y)) <= 1.2
            if categories:
                assert np.count_nonzero(x) == np.count_nonzero(y) == categories


def test_server_mixing():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from scripts.cifar import mixing

    sizes = np.array([5, 30, 8, 12])
    sim = np.array([[1.0, 0.1, 0.3, 0], [0.1, 1.0, 0, 0], [0.3, 0, 1.0, 0], [0, 0, 0, 1.0]])
    alpha, weights = mixing(sim, sizes, np.array([1, 2]), 990, 1000)
    np.testing.assert_allclose(
        alpha, [compute_alpha(990, 1000, 38, v, 2) if v in (5, 12) else 0 for v in sizes]
    )
    np.testing.assert_allclose(weights, [[0.25, 0.75], [1, 0], [0, 1], [0.5, 0.5]])


def test_accelerated_local_sgd():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from scripts.cifar import LocalSGD, lenet

    torch.manual_seed(7)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.randn(39, 3, 32, 32, device=device)
    y = torch.arange(39, device=device) % 10
    nets = [lenet(10, widths).to(device) for widths in ((32, 64, 512), (13, 26, 208))]
    ref = deepcopy(nets)
    engine = LocalSGD(x, y, *nets, device)
    engine.train(np.arange(39), np.random.default_rng(23))
    rng = np.random.default_rng(23)
    for target in (1, 0):
        active = ref[target]
        optimizer = torch.optim.SGD(active.parameters(), lr=0.1)
        for _ in range(2):
            order = rng.permutation(39)
            for start in range(0, 39, 32):
                # Equal convolution shapes avoid different cuDNN kernels for the tail.
                # Independently exclude padding by slicing before cross entropy.
                ids = order[start : start + 32]
                batch = x[np.pad(ids, (0, 32 - len(ids)))]
                labels = y[ids]
                optimizer.zero_grad()
                with torch.no_grad():
                    fixed = ref[1 - target](batch)
                torch.nn.functional.cross_entropy((active(batch) + fixed)[: len(ids)], labels).backward()
                torch.nn.utils.clip_grad_norm_(active.parameters(), 5.0)
                optimizer.step()
        torch.testing.assert_close(
            engine.vectors[target],
            torch.nn.utils.parameters_to_vector(active.parameters()),
            atol=1e-5,
            rtol=1e-4,
        )


def test_writer_split_uses_each_image_once():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from scripts.femnist import split_writers

    writers = np.tile(np.arange(7), 20)
    tr, te = split_writers(writers, 7)
    assert len(tr) == len(te) == 7
    np.testing.assert_array_equal(np.sort(np.concatenate(tr + te)), np.arange(len(writers)))
    for i, (train, test) in enumerate(zip(tr, te)):
        assert len(train) == 16 and len(test) == 4
        assert np.all(writers[train] == i) and np.all(writers[test] == i)


def test_augmentation_is_per_image_and_keeps_channels_aligned():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from scripts.cifar import augment_batch

    images = torch.arange(32 * 32 * 32).view(32, 1, 32, 32).float().repeat(1, 3, 1, 1)
    assert augment_batch(images, "none") is images
    for mode in ("flip", "crop-flip"):
        transformed = augment_batch(images, mode)
        assert transformed.shape == images.shape
        torch.testing.assert_close(transformed[:, 0], transformed[:, 2])
        torch.testing.assert_close(transformed // 1024, images // 1024)
        assert (transformed != images).any()


def test_cifar_presets_and_cli_overrides():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from scripts.cifar import parse_args

    for k in (10, 100):
        args = parse_args([] if k == 10 else ["--classes", "100"])
        assert (args.classes, args.clients, args.rounds, args.seed) == (k, 100, 1000, 7)
        assert (args.alpha, args.augmentation) == (0.1, "crop-flip")
        assert args.output.as_posix() == f"results/cifar/c{k}-n100-dir0.1-s7"
        assert (args.participation_rate, args.batch_size, args.learning_rate) == (0.1, 32, 0.1)
        assert (args.supervisor_epochs, args.inter_epochs, args.C, args.gamma) == (2, 2, 40, 3 / 7)
    other = parse_args(
        ["--classes", "100", "--clients", "50", "--categories", "20", "--seed", "9", "--augmentation", "none"]
    )
    assert other.output.as_posix() == "results/cifar/none/c100-n50-dense-s9"
    assert parse_args(["--rounds", "1"]).output != parse_args([]).output
