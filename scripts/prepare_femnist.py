"""Decode all 28x28 images in the Flower FEMNIST release without changing writer membership."""

import io
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image


def main():
    source = Path("data/femnist-flwr.parquet")
    file = pq.ParquetFile(source)
    images = np.empty((file.metadata.num_rows, 28, 28), dtype=np.uint8)
    labels = np.empty(len(images), dtype=np.int64)
    names = []
    offset = 0
    for batch in file.iter_batches(batch_size=4096):
        records = batch.to_pydict()
        names.extend(records["writer_id"])
        labels[offset : offset + len(batch)] = records["character"]
        for record in records["image"]:
            with Image.open(io.BytesIO(record["bytes"])) as img:
                assert img.size == (28, 28) and img.mode == "L"
                images[offset] = np.asarray(img)
            offset += 1
        if offset % 102400 == 0:
            print(offset)
    writers, wid = np.unique(names, return_inverse=True)
    sizes = np.bincount(wid)
    print(
        "samples",
        offset,
        "writers",
        len(writers),
        "minmax",
        sizes.min(),
        sizes.max(),
        "classes",
        len(np.unique(labels)),
    )
    print("range", images.min(), images.max(), "mean", images.mean())
    assert len(writers) == 3597 and offset == len(images) and len(np.unique(labels)) == 62
    np.savez("data/writers.npz", images=images, labels=labels, writers=writers, wid=wid)


if __name__ == "__main__":
    main()
