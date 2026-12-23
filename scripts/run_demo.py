#!/usr/bin/env python3
"""Run the small CPU demo (also available as ``python -m fedsimsup demo``)."""

from fedsimsup.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["demo", *__import__("sys").argv[1:]]))
