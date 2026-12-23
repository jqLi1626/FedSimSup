from fedsimsup.ablations import FedSimSupNoSimilarity, FedSimSupSerial
from fedsimsup.config import FedSimSupConfig
from fedsimsup.partition import make_synthetic_federated


def test_ablation_runners_execute():
    clients = make_synthetic_federated(
        num_clients=5,
        num_classes=3,
        samples_per_client=16,
        test_samples_per_client=8,
        seed=9,
    )
    config = FedSimSupConfig(rounds=2, participation_rate=0.4, seed=9)
    for runner_cls in (FedSimSupNoSimilarity, FedSimSupSerial):
        history = runner_cls(clients, config=config).run()
        assert len(history) == 2
