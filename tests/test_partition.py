import numpy as np

from fedsimsup.partition import dirichlet_partition, make_synthetic_federated, pathological_partition


def _assert_partition(parts, size):
    joined = np.concatenate(parts)
    assert len(joined) == size
    assert len(np.unique(joined)) == size
    assert set(joined.tolist()) == set(range(size))


def test_dirichlet_partition_conserves_examples():
    labels = np.repeat(np.arange(4), 50)
    parts = dirichlet_partition(labels, 8, alpha=0.5, min_samples=4, seed=3)
    _assert_partition(parts, len(labels))
    assert all(len(part) >= 4 for part in parts)


def test_pathological_partition_conserves_examples():
    labels = np.repeat(np.arange(5), 40)
    parts = pathological_partition(labels, 10, shards_per_client=2, seed=3)
    _assert_partition(parts, len(labels))


def test_synthetic_clients_are_usable():
    clients = make_synthetic_federated(
        num_clients=5, num_classes=3, samples_per_client=20, test_samples_per_client=10
    )
    assert len(clients) == 5
    assert all(client.num_samples == 20 for client in clients)
    assert all(client.x_train.shape[1] == 12 for client in clients)
