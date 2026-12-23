# FAQ

### Is this a secure federated-learning deployment?

No. It is a local simulation of the optimization and communication boundary.
It does not provide secure aggregation, encryption, differential privacy, or
transport authentication.

### Why are there no `.pt` files or datasets?

The training commands store datasets in `data/` and outputs in `results/`
by default. Git ignores both directories. Use `--data` and `--output` to
select other locations.

### Why does the default demo use NumPy?

It makes the algorithm testable on a clean CPU installation and keeps CI fast.
The optional PyTorch backend supplies convolutional models for image datasets.

### Does the server aggregate participating clients?

No. As in Eq. (6), a participating client's updated inter-learning model is
kept as-is. Eq. (7) mixes the uploaded states into clients that did not
participate in that round.
