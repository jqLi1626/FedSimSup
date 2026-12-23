"""Decode the train and validation parquet shards of ILSVRC/imagenet-1k."""

import argparse
import io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageOps

from scripts.image_config import preset


def convert(paths):
    source, target, side = paths
    if target.exists():
        with np.load(target) as saved:
            if saved["x"].shape[1:] != (side, side, 3):
                raise ValueError(f"Existing shard has another size: {target}")
        return
    table = pq.ParquetFile(source)
    n = table.metadata.num_rows
    images = np.empty((n, side, side, 3), np.uint8)
    labels = np.empty(n, np.int64)
    offset = 0
    for batch in table.iter_batches(batch_size=64, columns=["image", "label"], use_threads=False):
        records = batch.to_pydict()
        labels[offset : offset + len(batch)] = records["label"]
        for item in records["image"]:
            with Image.open(io.BytesIO(item["bytes"])) as image:
                rgb = image.convert("RGB")
                images[offset] = np.asarray(ImageOps.fit(rgb, (side, side), method=Image.Resampling.BILINEAR))
            offset += 1
    if offset != n or not 0 <= labels.min() <= labels.max() < 1000:
        raise ValueError(f"invalid rows or labels in {source}")
    temp = target.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez(stream, x=images, y=labels)
    temp.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    side = preset("imagenet", args.config)["image_size"]
    args.output.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(3) as pool:
        for split, parts in [("train", 294), ("validation", 14)]:
            files = [args.raw / f"{split}-{i:05d}-of-{parts:05d}.parquet" for i in range(parts)]
            pairs = [(f, args.output / (f.stem + ".npz"), side) for f in files]
            for i, _ in enumerate(pool.map(convert, pairs)):
                print(split, i + 1, parts, flush=True)


if __name__ == "__main__":
    main()
