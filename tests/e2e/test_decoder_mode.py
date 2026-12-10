"""End-to-end: a loader decodes an image path column in grey, read by two image processors."""

from pathlib import Path
import shlex
from typing import Any

from dqm_ml_job.cli import execute
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tests.utils.images import jpeg_bytes
import yaml

pytestmark = pytest.mark.timeout(600)


def _config(data: Path, images: Path, out: Path, mode: str | None) -> dict[str, Any]:
    decoder: dict[str, Any] = {"column": "image_path", "type": "image", "prefix": str(images)}
    if mode is not None:
        decoder["mode"] = mode
    return {
        "compute": {"progress_bar": False, "seed": 42},
        "dataloaders": {"loaders": [{"name": "photos", "type": "parquet", "path": str(data), "decoders": [decoder]}]},
        "features": {
            "outputs": {"path": str(out)},
            "processors": [
                {
                    "name": "visual",
                    "type": "image_features",
                    "features": ["luminosity"],
                    "normalize": False,
                    "columns": {"input": ["image_path"]},
                },
                {
                    "name": "embedding",
                    "type": "features_embeddings",
                    "columns": {"input": ["image_path"]},
                    "model": {"arch": "resnet18", "device": "cpu"},
                },
            ],
        },
    }


def _run(test_path: str, name: str, config: dict[str, Any]) -> pa.Table:
    folder = Path(test_path) / "e2e" / "fixtures" / "config" / "generated"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"decoders_{name}.yaml"
    path.write_text(yaml.dump(config, default_flow_style=False, sort_keys=False))
    execute(shlex.split(f"-p {path}"))
    return pq.read_table(config["features"]["outputs"]["path"])


def test_grey_decoder_read_by_two_processors(tmp_path: Path, test_path: str) -> None:
    """``mode: L`` keeps image_features' BT.709 luminosity and feeds the embedding a grey image."""
    images = tmp_path / "images"
    images.mkdir()
    for i in range(3):
        (images / f"{i}.jpg").write_bytes(jpeg_bytes(seed=i))
    data = tmp_path / "photos.parquet"
    pq.write_table(pa.table({"image_path": [f"{i}.jpg" for i in range(3)]}), data)

    colour = _run(test_path, "colour", _config(data, images, tmp_path / "colour.parquet", None))
    grey = _run(test_path, "grey", _config(data, images, tmp_path / "grey.parquet", "L"))

    assert grey.num_rows == 3
    np.testing.assert_allclose(
        grey.column("image_path_luminosity").to_pylist(), colour.column("image_path_luminosity").to_pylist(), atol=0.5
    )
    grey_embedding = np.asarray(grey.column("image_path_embedding").to_pylist())
    colour_embedding = np.asarray(colour.column("image_path_embedding").to_pylist())
    assert grey_embedding.shape == colour_embedding.shape
    assert not np.allclose(grey_embedding, colour_embedding)
