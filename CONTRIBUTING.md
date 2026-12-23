# Contributing

1. Create a virtual environment and install `requirements-dev.txt`.
2. Run `python -m pytest` and `python -m compileall -q fedsimsup scripts`.
3. Keep datasets, checkpoints, and generated reports out of commits.
4. Keep changes focused on the algorithm, reproducibility, or documentation.

Pull requests should describe the dataset split, seed, and configuration used
for any reported result.  Please do not upload private client data.
