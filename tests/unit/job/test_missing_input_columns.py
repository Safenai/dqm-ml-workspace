"""A named input column of a ``features`` or ``gap`` processor that no loader has stops the job at startup.

A column present in some loaders only is read where it is: the selections
lacking it warn and skip it. The ``metrics`` processors follow
``errors.tabular.on_missing_column`` instead (tested with the error policies).
"""

import io
import logging
from pathlib import Path
from typing import Any

from dqm_ml_job.cli import run
import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROWS = 4
COMPUTE = {"progress_bar": False}


def _png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (120, 60, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def data(tmp_path: Path) -> Path:
    """Two parts of a table with an image column ``image`` and a 2-wide embedding ``emb``, no ``photo`` column."""
    emb = pa.FixedSizeListArray.from_arrays(pa.array(np.arange(ROWS * 2, dtype=np.float32)), 2)
    path = tmp_path / "data.parquet"
    table = pa.table(
        {
            "id": range(ROWS),
            "part": ["p", "q"] * (ROWS // 2),
            "image": [_png()] * ROWS,
            "emb": emb,
        }
    )
    pq.write_table(table, path)
    return path


def _loader(data: Path) -> dict[str, Any]:
    return {
        "name": "d",
        "type": "parquet",
        "path": str(data),
        "id_column": "id",
        "split": {"by": "part", "values": ["p", "q"]},
    }


def _gap(column: str) -> dict[str, Any]:
    return {"name": "gap", "type": "domain_gap", "columns": {"input": [column]}, "distance": {"metric": "mmd_linear"}}


PROCESSORS = {
    "image_features": ("features", {"name": "visual", "type": "image_features", "features": ["luminosity"]}),
    "image_embedding": ("features", {"name": "embed", "type": "features_embeddings", "model": {"device": "cpu"}}),
    "domain_gap": ("gap", _gap("photo")),
}


@pytest.mark.parametrize("kind", sorted(PROCESSORS))
def test_column_in_no_loader_stops_at_startup(data: Path, tmp_path: Path, kind: str) -> None:
    """A named column in no loader's data stops the job before any batch, naming the processor and the column."""
    section, processor = PROCESSORS[kind]
    processor = {**processor, "columns": {"input": ["photo"]}}
    out = tmp_path / "out.parquet"
    config = {
        "compute": COMPUTE,
        "dataloaders": {"loaders": [_loader(data)]},
        section: {"outputs": {"path": str(out)}, "processors": [processor]},
    }

    with pytest.raises(ValueError, match=rf"\[{processor['name']}\] input column 'photo' is in no loader's data"):
        run(config)
    assert not out.exists()


def test_error_lists_columns_and_closest_name(data: Path, tmp_path: Path) -> None:
    """The error lists the available columns and the closest name."""
    config = {
        "compute": COMPUTE,
        "dataloaders": {"loaders": [_loader(data)]},
        "gap": {"outputs": {"path": str(tmp_path / "gap.parquet")}, "processors": [_gap("embs")]},
    }

    with pytest.raises(ValueError, match=r"\(did you mean 'emb'\?\); available columns: id, part, image, emb"):
        run(config)


def test_column_in_one_loader_of_two_warns_on_the_other(
    data: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A column in one loader only: the job runs, the selection lacking it warns and has no feature."""
    csv = tmp_path / "table.csv"
    csv.write_text("id,value\n10,1.0\n11,2.0\n")
    out = tmp_path / "features_{}-{}.parquet"
    processor = {**PROCESSORS["image_features"][1], "columns": {"input": ["image"]}}
    config = {
        "compute": COMPUTE,
        "dataloaders": {
            "loaders": [_loader(data), {"name": "table", "type": "csv", "path": str(csv), "id_column": "id"}]
        },
        "features": {"outputs": {"path": str(out)}, "processors": [processor]},
    }

    with caplog.at_level(logging.WARNING):
        run(config)

    assert "[visual] column 'image' not found in batch" in caplog.text
    rows = {path.name: pq.read_table(path) for path in tmp_path.glob("features_*.parquet")}
    with_feature = [name for name, table in rows.items() if "image_luminosity" in table.column_names]
    assert sorted(with_feature) == ["features_d_p-0.parquet", "features_d_q-0.parquet"]


def test_column_produced_by_another_processor_runs(data: Path, tmp_path: Path) -> None:
    """A gap input produced by a features processor (here a ``pca`` named ``project``) is no missing column."""
    out = tmp_path / "gap.parquet"
    project = {
        "name": "project",
        "type": "pca",
        "columns": {"input": ["emb"]},
        "encoder": {"mean": [0.0, 0.0], "components": [[1.0, 0.0], [0.0, 1.0]]},
    }
    config = {
        "compute": COMPUTE,
        "dataloaders": {"loaders": [_loader(data)]},
        "features": {"outputs": {"path": str(tmp_path / "features_{}-{}.parquet")}, "processors": [project]},
        "gap": {"outputs": {"path": str(out)}, "processors": [_gap("project")]},
    }

    run(config)
    assert out.exists()


def test_column_produced_from_a_pattern_runs(data: Path, tmp_path: Path) -> None:
    """A column produced from an input pattern (``ima*`` → ``image_luminosity``) is no missing column."""
    out = tmp_path / "features_{}-{}.parquet"
    visual = {**PROCESSORS["image_features"][1], "columns": {"input": ["ima*"]}}
    project = {
        "name": "project",
        "type": "pca",
        "columns": {"input": ["image_luminosity"]},
        "encoder": {"mean": [0.0], "components": [[1.0]]},
    }
    config = {
        "compute": COMPUTE,
        "dataloaders": {"loaders": [_loader(data)]},
        "features": {"outputs": {"path": str(out)}, "processors": [visual, project]},
    }

    run(config)
    assert "project" in pq.read_table(tmp_path / "features_d_p-0.parquet").column_names
