"""Smallest Python API example for FedSimSup."""

from fedsimsup.config import FedSimSupConfig
from fedsimsup.partition import make_synthetic_federated
from fedsimsup.simulator import FedSimSupNumpy

clients = make_synthetic_federated(num_clients=8, num_classes=4, seed=21)
config = FedSimSupConfig(rounds=10, participation_rate=0.25, seed=21)
trainer = FedSimSupNumpy(clients, config=config)
history = trainer.run()
print(f"final personalized accuracy: {history[-1].weighted_accuracy:.3f}")
