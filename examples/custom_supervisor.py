"""Show how the PyTorch backend can use a different supervisor per client."""

from fedsimsup.config import FedSimSupConfig
from fedsimsup.torch_backend import TorchFedSimSup, build_lenet, build_tiny_supervisor
from fedsimsup.torch_data import cifar10_clients

# This example is opt-in because it downloads CIFAR-10 and requires PyTorch.
clients = cifar10_clients("data/cifar10", num_clients=6, alpha=0.1)
factories = []
for client_id in range(len(clients)):
    # In a real deployment, choose this from the device's resource budget.
    if client_id % 2:
        factories.append(lambda classes: build_lenet(classes, in_channels=3, image_size=32))
    else:
        factories.append(lambda classes: build_tiny_supervisor(classes, in_channels=3, image_size=32))

trainer = TorchFedSimSup(
    clients,
    num_classes=10,
    config=FedSimSupConfig(rounds=5, participation_rate=0.5, device="cpu"),
    model_factory=lambda classes: build_lenet(classes, in_channels=3, image_size=32),
    supervisor_factories=factories,
)
history = trainer.run()
print(f"final accuracy: {history[-1].weighted_accuracy:.3f}")
