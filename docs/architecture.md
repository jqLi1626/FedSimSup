# Project architecture

The NumPy and PyTorch backends share the client partitioning, similarity
and aggregation modules.

```text
                  ┌──────────────────────────────┐
                  │ fedsimsup.cli / scripts       │
                  │ experiment orchestration      │
                  └──────────────┬───────────────┘
                                 │
       ┌─────────────────────────┼─────────────────────────┐
       │                         │                         │
┌──────▼──────┐           ┌──────▼──────┐           ┌──────▼──────┐
│ data +      │           │ simulator   │           │ torch       │
│ partition   │           │ NumPy       │           │ backend     │
└──────┬──────┘           └──────┬──────┘           └──────┬──────┘
       │                         │                         │
       └──────────────┬──────────┴──────────┬──────────────┘
                      ▼                     ▼
              similarity.py          aggregation.py
```

## Client boundary

`ClientDataset` is consumed by a local trainer. The server-side functions only
receive parameter states, sample counts, and normalized label proportions. The
supervisor state is held in `supervisor_states` (or the corresponding PyTorch
module) and is never included in an upload.

## Adding a dataset

1. Load centralized arrays or implement a lazy local dataset.
2. Use `build_clients` with `strategy="dirichlet"` or `"pathological"`.
3. Ensure every client exposes train/test labels and `num_classes`.
4. Select a model backend. The server algorithm does not depend on the data
   source.

## Adding a supervisor architecture

The PyTorch trainer accepts one factory per client:

```python
trainer = TorchFedSimSup(
    clients,
    num_classes=10,
    model_factory=lambda c: build_lenet(c),
    supervisor_factories=[my_transformer_factory, my_cnn_factory, ...],
)
```

Each supervisor must return logits with the same class dimension as the
inter-learning model. Its internal feature extractor and parameter count may
differ across clients; only inter-learning state dictionaries are mixed.
