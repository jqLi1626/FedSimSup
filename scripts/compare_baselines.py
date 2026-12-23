#!/usr/bin/env python3
"""Compare FedSimSup with Local, FedAvg, and FedProx on synthetic clients."""

from fedsimsup.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["compare", *__import__("sys").argv[1:]]))
