import json

import numpy as np

from fedsimsup.data import build_clients, summarize_clients
from fedsimsup.torch_data import femnist_clients


def test_build_clients_and_summary_are_conservative():
    x_train = np.arange(80, dtype=np.float32).reshape(40, 2)
    y_train = np.repeat(np.arange(4), 10)
    x_test = np.arange(40, dtype=np.float32).reshape(20, 2)
    y_test = np.repeat(np.arange(4), 5)
    clients = build_clients(
        x_train,
        y_train,
        x_test,
        y_test,
        num_clients=4,
        num_classes=4,
        alpha=0.8,
        min_train_samples=4,
        seed=2,
    )
    assert sum(client.num_samples for client in clients) == 40
    assert sum(len(client.y_test) for client in clients) == 20
    assert all("label_proportions" in row for row in summarize_clients(clients))


def test_femnist_leaf_json_adapter(tmp_path):
    source = tmp_path / "leaf.json"
    source.write_text(
        json.dumps(
            {
                "users": ["alice"],
                "user_data": {
                    "alice": {
                        "x": [[[i]] for i in range(6)],
                        "y": [0, 1, 0, 1, 0, 1],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    clients = femnist_clients(source, num_classes=2, seed=1)
    assert len(clients) == 1
    assert clients[0].num_samples + len(clients[0].y_test) == 6
