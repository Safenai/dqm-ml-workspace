"""Small images for job tests: valid, truncated and unreadable JPEG bytes."""

import io
from pathlib import Path

import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq


def jpeg_bytes(seed: int = 0, size: int = 32) -> bytes:
    """A random RGB image encoded as JPEG."""
    pixels = np.random.default_rng(seed).integers(0, 256, (size, size, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels, "RGB").save(buffer, format="JPEG")
    return buffer.getvalue()


def truncated_jpeg(seed: int = 0) -> bytes:
    """A JPEG cut in half: recognized as JPEG, fails to decode."""
    data = jpeg_bytes(seed)
    return data[: len(data) // 2]


def write_images_parquet(path: Path, images: list[bytes | None], **columns: list[object]) -> Path:
    """A parquet file with an ``image_bytes`` column and optional extra columns."""
    table = pa.table({"image_bytes": pa.array(images, type=pa.binary()), **columns})
    pq.write_table(table, path)
    return path
