"""Configuration, group accounting and CIFAR comparison protocols."""

import itertools
import json

import numpy as np
import pytest

from scripts.image_config import CONFIGS, parse_image_args, training_config
from scripts.run_studies import HEADERS, REFERENCE, experiment, parse_args, read_scores, summarize, variants


@pytest.mark.parametrize("dataset", ["cifar", "femnist", "imagenet"])
def test_json_settings_reach_optimizer_and_sampling(tmp_path, dataset):
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps(
            dict(
                rounds=4,
                seed=9,
                num_clients=50,
                participation_rate=0.15,
                batch_size=16,
                supervisor_epochs=3,
                inter_epochs=5,
                learning_rate=0.025,
                C=10,
                gamma=1 / 3,
                eval_every=2,
                outputs="custom",
            )
        )
    )
    args = parse_image_args(dataset, ["--data", "input", "--config", str(path), "--seed", "11"])
    cfg = training_config(args)
    assert (cfg.rounds, cfg.clients_per_round, cfg.seed, cfg.eval_every) == (4, 8, 11, 2)
    assert (cfg.batch_size, cfg.supervisor_epochs, cfg.inter_epochs) == (16, 3, 5)
    assert (cfg.learning_rate, cfg.c, cfg.gamma) == (0.025, 10, 1 / 3)
    assert args.output.parts[0] == "custom"


def test_cifar_config_selects_dataset_and_cli_controls_split():
    config = str(CONFIGS / "cifar100.json")
    args = parse_image_args("cifar", ["--config", config, "--categories", "20", "--clients", "50"])
    assert args.classes == 100 and args.output.name == "c100-n50-dense-s7"
    with pytest.raises(ValueError, match="Expected"):
        parse_image_args("cifar", ["--classes", "10", "--config", config])


def test_femnist_and_imagenet_defaults_and_bad_overrides(tmp_path):
    writers = parse_image_args("femnist", ["--data", "writers.npz"])
    images = parse_image_args("imagenet", ["--data", "prepared"])
    assert training_config(writers).clients_per_round == 36
    assert writers.test_fraction == 0.2 and not hasattr(writers, "alpha")
    assert training_config(images).clients_per_round == 10
    assert (images.image_size, images.alpha, images.augmentation) == (64, 0.1, "flip")
    path = tmp_path / "override.json"
    path.write_text('{"dataset": "cifar100"}')
    with pytest.raises(ValueError, match="Expected"):
        parse_image_args("femnist", ["--config", str(path), "--data", "writers.npz"])
    path.write_text('{"participaton_rate": 0.1}')
    with pytest.raises(ValueError, match="Unknown"):
        parse_image_args("imagenet", ["--config", str(path), "--data", "prepared"])


def test_complete_study_plan_has_distinct_runs_and_shared_control():
    args = parse_args(["all"])
    plan = [
        experiment(args, *case)
        for case in itertools.product((10, 100), (50, 100), (0.1, 0.5), args.seeds, variants("all"))
    ]
    assert len(plan) == len({p.output for p in plan}) == 168
    assert all(p.eval_every == 1 and p.rounds == 1000 for p in plan)
    assert set(variants("all")) == set().union(*(variants(name) for name in HEADERS))
    assert {v[1:] for v in variants("sensitivity")} == {(10, 1 / 3), (20, 2 / 5), (40, 2 / 5), (40, 3 / 7)}


def test_table_metrics_do_not_impute_a_missing_threshold(tmp_path):
    rows = {k: [] for k in HEADERS}
    a = ({"mean": 0.7}, {1: 0.2, 2: 0.6, 3: 0.7})
    b = ({"mean": 0.4}, {1: 0.2, 2: 0.3, 3: 0.4})
    tcl = ({"mean": 0.4, "groups": {"T": 0.5, "C": 0.3, "L": 0.4}}, b[1])
    summarize(rows, (10, 50, 0.1), {REFERENCE: [a, b], ("tcl", 40, 3 / 7): [tcl]}, 3)
    assert [r[4] for r in rows["supervisors"]] == ["fedsimsup", "T", "C", "L", "TCL"]
    assert rows["ablations"][0][-3:] == [1, None, None]
    assert [r[6] for r in rows["sensitivity"]] == [1, 2, 3]
    assert rows["sensitivity"][1][7] == pytest.approx(0.45)
    (tmp_path / "final.json").write_text('{"round": 3,"mean": 0.7}')
    (tmp_path / "metrics.jsonl").write_text('{"round": 3, "mean": 0.7}\n')
    with pytest.raises(ValueError, match="every round"):
        read_scores(tmp_path, 3)


def test_serial_capacity_and_private_head():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from fedsimsup.image_studies import study_models
    from scripts.cifar import LocalSGD, lenet

    args = parse_image_args("cifar", ["--variant", "serial"])
    model = lenet(10, (32, 64, 512))
    sup = lenet(10, (13, 26, 208))
    trunk, branches = study_models(args, model, sup)
    head = branches["head"]
    before = sum(p.numel() for p in itertools.chain(model.parameters(), sup.parameters()))
    after = sum(p.numel() for p in itertools.chain(trunk.parameters(), head.parameters()))
    assert abs(before - after) / before < 0.001
    x = torch.randn(32, 3, 32, 32)
    engine = LocalSGD(x, torch.arange(32) % 10, trunk, head, "cpu", serial=True)
    engine.indices.copy_(torch.arange(32))
    torch.testing.assert_close(engine.logits(x), head(trunk(x)))
    for target in [1, 0]:
        fixed = engine.vectors[1 - target].clone()
        active = engine.vectors[target].clone()
        engine.step(target)
        assert torch.equal(fixed, engine.vectors[1 - target])
        assert not torch.equal(active, engine.vectors[target])


def test_tcl_private_weights_and_subgroup_metrics(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from fedsimsup import image_studies
    from scripts.cifar import train

    def small_transformer(classes, weights):
        return torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3072, classes))

    monkeypatch.setattr(image_studies, "deit_supervisor", small_transformer)
    args = parse_image_args(
        "cifar", ["--variant", "tcl", "--rounds", "2", "--eval-every", "1", "--output", str(tmp_path)]
    )
    args.clients = 6
    args.participation_rate = 0.5
    x = torch.randn(24, 3, 32, 32)
    y = np.arange(24) % 10
    parts = np.arange(24).reshape(6, 4)
    train(args, [(x, y), (x, y)], parts, parts)
    config = json.loads((tmp_path / "config.json").read_text())
    result, _ = read_scores(tmp_path, 2)
    names = np.array(config["supervisors"])
    assert names.tolist() == image_studies.supervisor_types(6, 7)
    assert len(set(config["private_parameters"].values())) == 3
    for name in "TCL":
        values = np.array(result["correct"])[names == name] / 4
        assert result["groups"][name] == pytest.approx(values.mean())
    assert result["mean"] == pytest.approx(np.mean(result["correct"]) / 4)


def test_no_similarity_uses_direct_average_only_for_inactive_clients():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from scripts.cifar import mixing

    alpha, weights = mixing(None, np.array([1, 2, 3]), np.array([0, 2]), 1000, 1000)
    np.testing.assert_array_equal(alpha, [0, 1, 0])
    np.testing.assert_allclose(weights[1], [0.25, 0.75])


def test_resumed_metrics_match_checkpoint(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from scripts import cifar

    def tiny(classes, *args):
        return torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3, classes))

    monkeypatch.setattr(cifar, "lenet", tiny)
    args = parse_image_args(
        "cifar",
        ["--rounds", "252", "--eval-every", "1", "--augmentation", "none", "--output", str(tmp_path)],
    )
    args.clients = 2
    args.batch_size = 2
    data = [(torch.rand(4, 3, 1, 1), np.arange(4))] * 2
    parts = np.arange(4).reshape(2, 2)
    original = cifar.mixing

    def interrupt(similarity, sizes, selected, step, *args):
        if step == 252:
            raise InterruptedError
        return original(similarity, sizes, selected, step, *args)

    monkeypatch.setattr(cifar, "mixing", interrupt)
    with pytest.raises(InterruptedError):
        cifar.train(args, data, parts, parts)
    monkeypatch.setattr(cifar, "mixing", original)
    cifar.train(args, data, parts, parts)
    result, scores = read_scores(tmp_path, 252)
    assert result["round"] == len(scores) == 252


@pytest.mark.parametrize("name", ["cifar", "femnist", "imagenet"])
def test_train_help_lists_dataset_options(name, capsys):
    from scripts.train import main

    with pytest.raises(SystemExit) as result:
        main([name, "--help"])
    assert result.value.code == 0
    help_text = capsys.readouterr().out
    assert name in help_text and "--config" in help_text
    assert ("--classes" in help_text) == (name == "cifar")


def test_study_commands():
    for alias, name in zip(["table4", "table5", "figure9"], ["supervisors", "ablations", "sensitivity"]):
        assert parse_args([alias]).study == parse_args([name]).study == name
