#!/usr/bin/env python3
"""Build a responsive-friendly collage from the paper figure crops.

The README uses this single image instead of an HTML table. GitHub's table
renderer can squeeze images of different aspect ratios on narrow screens;
putting the cards into one raster canvas keeps spacing deterministic.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


def _font(size: int, bold: bool = False):
    candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _fit(image: Image.Image, width: int, height: int) -> Image.Image:
    resampling = getattr(Image, "Resampling", Image)
    return ImageOps.contain(image.convert("RGB"), (width, height), resampling.LANCZOS)


def _card(
    canvas: Image.Image,
    image: Image.Image,
    box: tuple[int, int, int, int],
    label: str,
    *,
    label_color: tuple[int, int, int],
) -> None:
    draw = ImageDraw.Draw(canvas)
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, radius=22, fill=(255, 255, 255), outline=(226, 232, 240), width=3)
    draw.text((x0 + 28, y0 + 20), label, font=_font(25, bold=True), fill=label_color)
    image_box = (x0 + 28, y0 + 70, x1 - 28, y1 - 24)
    fitted = _fit(image, image_box[2] - image_box[0], image_box[3] - image_box[1])
    px = image_box[0] + (image_box[2] - image_box[0] - fitted.width) // 2
    py = image_box[1] + (image_box[3] - image_box[1] - fitted.height) // 2
    canvas.paste(fitted, (px, py))


def build(input_dir: Path, output: Path, width: int = 1600) -> None:
    figure2 = Image.open(input_dir / "figure2-convergence.png")
    figure3 = Image.open(input_dir / "figure3-similarity-ablation.png")
    figure4 = Image.open(input_dir / "figure4-parallel-ablation.png")
    margin = 70
    gap = 28
    header = 155
    figure2_height = 760
    small_height = 410
    footer = 72
    height = header + figure2_height + gap + small_height + footer + margin * 2
    canvas = Image.new("RGB", (width, height), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (margin, margin - 8), "FedSimSup · paper snapshots", font=_font(38, bold=True), fill=(30, 41, 59)
    )
    draw.text(
        (margin, margin + 49),
        "ICCV 2025 results and ablations",
        font=_font(22),
        fill=(100, 116, 139),
    )
    accent = (91, 33, 182)
    _card(
        canvas,
        figure2,
        (margin, header, width - margin, header + figure2_height),
        "FIGURE 2  ·  GLOBAL-ROUND CONVERGENCE",
        label_color=accent,
    )
    half = (width - margin * 2 - gap) // 2
    y = header + figure2_height + gap
    _card(
        canvas,
        figure3,
        (margin, y, margin + half, y + small_height),
        "FIGURE 3  ·  SIMILARITY ABLATION",
        label_color=(15, 118, 110),
    )
    _card(
        canvas,
        figure4,
        (margin + half + gap, y, width - margin, y + small_height),
        "FIGURE 4  ·  PARALLEL ARCHITECTURE",
        label_color=(194, 65, 12),
    )
    draw.text(
        (margin, height - footer + 8),
        "Source: Liu et al., Personalized Federated Learning under Local Supervision, ICCV 2025.",
        font=_font(17),
        fill=(100, 116, 139),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, format="PNG", optimize=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("assets/figures"))
    parser.add_argument("--output", type=Path, default=Path("assets/figures/paper-results-overview.png"))
    parser.add_argument("--width", type=int, default=1600)
    args = parser.parse_args()
    build(args.input, args.output, args.width)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
