"""What the ``image_embedding`` ``type`` does in a job.

- ``type: image_embedding`` runs the Image Embedding processor.
- ``type: features_embeddings``, its former name, still runs it with the
  same results, and one warning at startup says it is deprecated and names
  ``image_embedding``.
"""

import logging
from pathlib import Path
from typing import Any

from dqm_ml_job.cli import run
import pyarrow.parquet as pq
import pytest
from tests.utils.images import jpeg_bytes, write_images_parquet

pytest.importorskip("dqm_ml_pytorch")

ROWS = 6


@pytest.fixture
def data(tmp_path: Path) -> Path:
    """Six random JPEG images with an id."""
    return write_images_parquet(
        tmp_path / "images.parquet", [jpeg_bytes(seed=i, size=24) for i in range(ROWS)], id=list(range(ROWS))
    )


def _job(data: Path, out: Path, processor_type: str) -> dict[str, Any]:
    processor = {
        "name": "embed",
        "type": processor_type,
        "columns": {"input": ["image_bytes"]},
        "model": {"arch": "resnet18", "device": "cpu"},
        "infer": {"width": 32, "height": 32},
    }
    return {
        "compute": {"progress_bar": False},
        "dataloaders": {"loaders": [{"name": "d", "type": "parquet", "path": str(data), "id_column": "id"}]},
        "features": {"outputs": {"path": str(out)}, "processors": [processor]},
    }


def _deprecation_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and "deprecated" in r.getMessage()]


def test_features_embeddings_runs_as_image_embedding_and_warns(
    data: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The former name gives the same embeddings as ``image_embedding``, with one deprecation warning."""
    current = tmp_path / "current.parquet"
    former = tmp_path / "former.parquet"
    with caplog.at_level(logging.WARNING):
        run(_job(data, current, "image_embedding"))
    assert _deprecation_warnings(caplog) == []
    caplog.clear()

    with caplog.at_level(logging.WARNING):
        run(_job(data, former, "features_embeddings"))

    assert pq.read_table(former).equals(pq.read_table(current))
    warnings = _deprecation_warnings(caplog)
    assert len(warnings) == 1
    assert "'features_embeddings'" in warnings[0]
    assert "next release" in warnings[0]
    assert "'image_embedding'" in warnings[0]
