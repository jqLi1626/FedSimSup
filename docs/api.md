# API map

Start with [the NumPy example](../examples/minimal_numpy.py) or use the
following modules to build a custom trainer.

- `fedsimsup.FedSimSupConfig` — validated training configuration.
- `fedsimsup.partition` — Dirichlet/pathological splitters and a local demo
  generator.
- `fedsimsup.similarity` — label histograms and cosine similarities.
- `fedsimsup.aggregation` — Eq. (7)--(10) and backend-neutral state mixing.
- `fedsimsup.simulator.FedSimSupNumpy` — executable CPU reference.
- `fedsimsup.torch_backend.TorchFedSimSup` — optional PyTorch image runner.
- `fedsimsup.experiment` — baseline comparison and report export.

To add a model, keep the server contract (`mapping[str, array]` in the NumPy
path or `state_dict()` in the PyTorch path) and provide logits for both the
inter-learning model and the local supervisor.  No client data loader needs to
be changed.
