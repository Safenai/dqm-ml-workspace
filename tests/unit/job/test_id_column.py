"""A loader's ``id_column`` identifies its rows in the features output.

Without ``id_column`` the job warns (it will be required in the next
release); ``id_column: false`` runs without one, on purpose, with no
warning. When set, the column must exist and hold no null; it is read even
when no processor uses it, always written to the features output and cannot
be excluded. Each loader keeps its own id column name; the output metadata
maps each loader to it.
"""

import json
import logging
from pathlib import Path
import re
from typing import Any

from dqm_ml_job.cli import run
import pyarrow.parquet as pq
import pytest
from tests.utils.images import jpeg_bytes, write_images_parquet

ID_METADATA = b"dqm_ml.id_columns"


def _images(path: Path, ids: list[Any], id_name: str = "sample_id") -> Path:
    return write_images_parquet(
        path, [jpeg_bytes(i) for i in range(len(ids))], **{id_name: ids, "label": ["x"] * len(ids)}
    )


def _loader(name: str, data: Path, id_column: str | bool | None = "sample_id", batch_size: int = 10) -> dict[str, Any]:
    loader: dict[str, Any] = {"name": name, "type": "parquet", "path": str(data), "batch_size": batch_size}
    if id_column is not None:
        loader["id_column"] = id_column
    return loader


def _job(loaders: list[dict[str, Any]], out: Path, **outputs: Any) -> dict[str, Any]:
    return {
        "compute": {"progress_bar": False},
        "dataloaders": {"loaders": loaders},
        "features": {
            "outputs": {"path": str(out), **outputs},
            "processors": [
                {
                    "name": "visual",
                    "type": "image_features",
                    "features": ["blur"],
                    "columns": {"input": ["image_bytes"]},
                }
            ],
        },
    }


def test_no_id_column_warns(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """A loader without ``id_column`` runs, with a warning naming it, the next release and the opt-out."""
    data = _images(tmp_path / "data.parquet", ["a", "b"])

    with caplog.at_level(logging.WARNING):
        run(_job([_loader("data", data, id_column=None)], tmp_path / "out.parquet"))

    assert re.search(
        r"\[data\] no id_column: id_column will be required in the next release; set id_column: <column>, "
        r"or id_column: false to run without traceability",
        caplog.text,
    )


def test_id_column_false_runs_without_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """``id_column: false`` runs with no id warning; the features output holds no id column nor id map."""
    data = _images(tmp_path / "data.parquet", ["a", "b"])
    out = tmp_path / "out.parquet"

    with caplog.at_level(logging.WARNING):
        run(_job([_loader("data", data, id_column=False)], out, include=["image_bytes_blur"]))

    assert "id_column" not in caplog.text
    table = pq.read_table(out)
    assert table.num_rows == 2
    assert "sample_id" not in table.column_names
    assert ID_METADATA not in (table.schema.metadata or {})


def test_id_column_false_next_to_an_id_column(tmp_path: Path) -> None:
    """One loader with ``id_column``, one with ``false``: ids for the first, null for the other, one map entry."""
    first = _images(tmp_path / "a.parquet", ["a0", "a1"])
    second = _images(tmp_path / "b.parquet", ["b0"])
    out = tmp_path / "out.parquet"

    run(_job([_loader("a", first), _loader("b", second, id_column=False)], out))

    table = pq.read_table(out)
    assert table.select(["selection", "sample_id"]).to_pylist() == [
        {"selection": "a", "sample_id": "a0"},
        {"selection": "a", "sample_id": "a1"},
        {"selection": "b", "sample_id": None},
    ]
    assert json.loads(table.schema.metadata[ID_METADATA]) == {"a": "sample_id"}


def test_missing_id_column_fails(tmp_path: Path) -> None:
    """An ``id_column`` absent from the data stops the job, naming the loader and the columns there."""
    data = _images(tmp_path / "data.parquet", ["a", "b"])

    job = _job([_loader("data", data, id_column="uid")], tmp_path / "out.parquet")
    with pytest.raises(ValueError, match=r"\[data\] id_column 'uid' not found; available columns: .*sample_id"):
        run(job)


def test_null_id_fails(tmp_path: Path) -> None:
    """A null id in the second batch stops the job, naming the loader and the batch."""
    ids: list[Any] = [f"r{i}" for i in range(20)]
    ids[15] = None
    data = _images(tmp_path / "data.parquet", ids)

    job = _job([_loader("data", data)], tmp_path / "out.parquet")
    with pytest.raises(ValueError, match=r"\[data\] id_column 'sample_id' has a null value in batch 2"):
        run(job)


def test_id_written_whatever_include(tmp_path: Path) -> None:
    """``include`` without the id column: the output still holds it, equal to the input row by row."""
    ids = [f"r{i}" for i in range(15)]
    data = _images(tmp_path / "data.parquet", ids)
    out = tmp_path / "out.parquet"

    run(_job([_loader("data", data)], out, include=["image_bytes_blur"]))

    table = pq.read_table(out)
    assert {"sample_id", "image_bytes_blur"} <= set(table.column_names)
    assert "label" not in table.column_names
    assert table.column("sample_id").to_pylist() == ids


def test_excluding_id_column_fails(tmp_path: Path) -> None:
    """``exclude`` matching the id column is refused at startup, with a hint."""
    data = _images(tmp_path / "data.parquet", ["a", "b"])

    job = _job([_loader("data", data)], tmp_path / "out.parquet", exclude=["sample_*"])
    with pytest.raises(ValueError, match=r"exclude matches the id_column 'sample_id' of loader 'data'.*always written"):
        run(job)


def test_loaders_keep_their_id_names(tmp_path: Path) -> None:
    """Two loaders, ``sample_id`` and ``uid``: both columns written, null for the other loader's rows."""
    first = _images(tmp_path / "a.parquet", ["a0", "a1"])
    second = _images(tmp_path / "b.parquet", [10, 11, 12], id_name="uid")
    out = tmp_path / "out.parquet"

    run(_job([_loader("a", first), _loader("b", second, id_column="uid")], out))

    table = pq.read_table(out)
    rows = table.select(["selection", "sample_id", "uid"]).to_pylist()
    assert rows == [
        {"selection": "a", "sample_id": "a0", "uid": None},
        {"selection": "a", "sample_id": "a1", "uid": None},
        {"selection": "b", "sample_id": None, "uid": 10},
        {"selection": "b", "sample_id": None, "uid": 11},
        {"selection": "b", "sample_id": None, "uid": 12},
    ]
    assert json.loads(table.schema.metadata[ID_METADATA]) == {"a": "sample_id", "b": "uid"}


def test_id_columns_metadata_per_selection_files(tmp_path: Path) -> None:
    """With one file per selection, each file carries the loader → id column map."""
    data = _images(tmp_path / "data.parquet", ["a", "b"])

    run(_job([_loader("data", data)], tmp_path / "features_{}.parquet"))

    (written,) = tmp_path.glob("features_*.parquet")
    assert json.loads(pq.read_schema(written).metadata[ID_METADATA]) == {"data": "sample_id"}
