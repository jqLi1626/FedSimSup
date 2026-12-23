import numpy as np
import pytest

from fedsimsup.config import FedSimSupConfig
from fedsimsup.torch_backend import TorchFedSimSup, build_lenet, build_tiny_supervisor
from fedsimsup.types import ClientDataset

torch = pytest.importorskip("torch")


def test_torch_backend_runs_one_round_on_tiny_images():
    rng = np.random.default_rng(1)
    clients = []
    for _ in range(2):
        train_x = rng.normal(size=(6, 1, 8, 8)).astype(np.float32)
        test_x = rng.normal(size=(4, 1, 8, 8)).astype(np.float32)
        train_y = np.asarray([0, 1, 0, 1, 0, 1])
        test_y = np.asarray([0, 1, 0, 1])
        clients.append(ClientDataset(train_x, train_y, test_x, test_y, 2))
    config = FedSimSupConfig(
        rounds=1,
        participation_rate=0.5,
        supervisor_epochs=1,
        inter_epochs=1,
        batch_size=2,
        learning_rate=0.01,
        seed=2,
    )
    trainer = TorchFedSimSup(
        clients,
        num_classes=2,
        config=config,
        model_factory=lambda classes: build_lenet(classes, in_channels=1, image_size=8),
        supervisor_factories=[
            lambda classes: build_tiny_supervisor(classes, in_channels=1, image_size=8) for _ in clients
        ],
    )
    history = trainer.run()
    assert len(history) == 1
    assert 0.0 <= history[0].weighted_accuracy <= 1.0
