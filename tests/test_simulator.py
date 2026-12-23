import numpy as np

from fedsimsup.config import FedSimSupConfig
from fedsimsup.partition import make_synthetic_federated
from fedsimsup.simulator import FedSimSupNumpy


def test_simulator_is_deterministic_and_keeps_history():
    clients = make_synthetic_federated(
        num_clients=6,
        num_classes=3,
        samples_per_client=30,
        test_samples_per_client=15,
        seed=11,
    )
    config = FedSimSupConfig(rounds=4, participation_rate=0.5, seed=12)
    first = FedSimSupNumpy(clients, config=config)
    second = FedSimSupNumpy(clients, config=config)
    history_a = first.run()
    history_b = second.run()
    assert len(history_a) == 4
    assert [row.participating_clients for row in history_a] == [
        row.participating_clients for row in history_b
    ]
    np.testing.assert_allclose(
        [row.weighted_accuracy for row in history_a],
        [row.weighted_accuracy for row in history_b],
    )
    assert all(0 <= row.weighted_accuracy <= 1 for row in history_a)
    assert all(row.beta > 0 for row in history_a)
