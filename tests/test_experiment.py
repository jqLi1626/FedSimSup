from fedsimsup.config import FedSimSupConfig
from fedsimsup.experiment import compare_methods, make_report
from fedsimsup.partition import make_synthetic_federated


def test_comparison_report_contains_all_methods():
    clients = make_synthetic_federated(
        num_clients=4, num_classes=3, samples_per_client=18, test_samples_per_client=8
    )
    results = compare_methods(
        ["FedSimSup", "FedAvg"],
        clients,
        config=FedSimSupConfig(rounds=2, participation_rate=0.5, seed=2),
    )
    report = make_report(results)
    assert set(report["methods"]) == {"FedSimSup", "FedAvg"}
    assert len(report["methods"]["FedSimSup"]["rounds"]) == 2
