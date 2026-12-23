import importlib
from argparse import Namespace
from pathlib import Path

from fedsimsup.config import FedSimSupConfig
from fedsimsup.config_io import apply_json_config


def test_client_sampling_uses_ceiling():
    config = FedSimSupConfig(rounds=2, participation_rate=0.21).with_num_clients(10)
    assert config.clients_per_round == 3


def test_torch_backend_is_lazy_importable():
    module = importlib.import_module("fedsimsup.torch_backend")
    assert callable(module.build_lenet)


def test_json_config_respects_explicit_cli_values(tmp_path: Path):
    config = tmp_path / "config.json"
    config.write_text('{"rounds": 20, "outputs": "from-config"}', encoding="utf-8")
    args = Namespace(config=config, rounds=3, output=Path("from-cli"), _provided_options={"rounds", "output"})
    apply_json_config(args)
    assert args.rounds == 3
    assert args.output == Path("from-cli")
