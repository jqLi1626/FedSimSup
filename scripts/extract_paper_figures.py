#!/usr/bin/env python3
"""Crop the paper's vector figures for the README.

Usage (optional asset-maintenance dependency):

    python scripts/extract_paper_figures.py paper.pdf assets/figures

Install `PyMuPDF` locally when regenerating these presentation assets. This
script is not part of the training dependency set.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", type=Path)
    parser.add_argument("output", type=Path, default=Path("assets/figures"), nargs="?")
    args = parser.parse_args()
    try:
        import pymupdf
    except ImportError as exc:  # pragma: no cover - optional maintenance tool
        raise SystemExit("Install PyMuPDF to regenerate paper figures") from exc
    args.output.mkdir(parents=True, exist_ok=True)
    document = pymupdf.open(args.pdf)
    figures = {
        # Plot panels only; captions are typeset by the README/collage so they
        # do not collide when the images are resized responsively.
        "figure2-convergence.png": (6, (55, 510, 295, 681)),
        "figure3-similarity-ablation.png": (7, (50, 350, 300, 425)),
        "figure4-parallel-ablation.png": (7, (50, 450, 300, 512)),
    }
    for filename, (page_number, coordinates) in figures.items():
        pixmap = document[page_number].get_pixmap(
            matrix=pymupdf.Matrix(3, 3),
            clip=pymupdf.Rect(*coordinates),
            alpha=False,
        )
        pixmap.save(args.output / filename)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
