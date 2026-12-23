"""Inspect the metadata used by the server without touching raw examples."""

import numpy as np

from fedsimsup.partition import make_synthetic_federated
from fedsimsup.similarity import cosine_similarity_matrix

clients = make_synthetic_federated(num_clients=6, num_classes=4, seed=4)
matrix = cosine_similarity_matrix([client.label_proportions for client in clients])
np.set_printoptions(precision=2, suppress=True)
print("label proportions:")
print(np.asarray([client.label_proportions for client in clients]))
print("\nserver similarity matrix:")
print(matrix)
