"""The CSV loader reads in batches of ``batch_size`` rows, through its storage.

A CSV loader with a ``storage`` reads the CSV file and the images it lists
through that storage. The file is read ``batch_size`` rows at a time; every
column keeps one type in every batch, and the batch-invariant results equal
a single-batch read. A parquet loader without ``batch_size`` reads 10 000
rows per batch.
"""

from pathlib import Path
from typing import Any

from dqm_ml_core.models.config import JobConfig
from dqm_ml_job.cli import _init_dataloaders, _resolve_compute_config, run
from dqm_ml_job.dataloaders import files as files_module
import pandas as pd
import pyarrow as pa
import pyarrow.fs as pafs
import pyarrow.parquet as pq
import pytest
from tests.utils.images import jpeg_bytes


def _selection(loader: dict[str, Any]) -> Any:
    """The bootstrapped first selection of ``loader``, built as the job builds it."""
    validated = JobConfig.model_validate({"dataloaders": {"loaders": [loader]}})
    built = _init_dataloaders(validated, _resolve_compute_config(validated))[loader["name"]]
    selection = built.get_selections()[0]
    selection.bootstrap([])
    return selection


def _write_csv(path: Path, rows: int) -> Path:
    """``rows`` rows; ``label`` takes the value ``late`` only in the last five rows."""
    labels = ["early"] * (rows - 5) + ["late"] * 5
    notes = [None] * 10 + ["text"] * (rows - 10)
    frame = pd.DataFrame({"value": [float(i) for i in range(rows)], "label": labels, "note": notes})
    frame.to_csv(path, index=False)
    return path


def test_batches_of_batch_size_rows(tmp_path: Path) -> None:
    """25 rows read 10 at a time: batches of 10, 10 and 5; the progress total is 3 batches of 25 rows."""
    data = _write_csv(tmp_path / "data.csv", 25)

    selection = _selection({"name": "data", "type": "csv", "path": str(data), "batch_size": 10})

    assert [batch.num_rows for batch in selection] == [10, 10, 5]
    assert (len(selection), selection.get_nb_batches()) == (25, 3)


def test_every_batch_has_the_same_schema(tmp_path: Path) -> None:
    """A column empty in the first batch, and a categorical value seen only in the last batch, keep one type."""
    data = _write_csv(tmp_path / "data.csv", 25)
    loader = {
        "name": "data",
        "type": "csv",
        "path": str(data),
        "batch_size": 10,
        "transform": [{"column": "label", "to_type": "categorical", "in_place": True}],
    }

    schemas = {batch.schema for batch in _selection(loader)}

    assert len(schemas) == 1
    schema = schemas.pop()
    assert pa.types.is_dictionary(schema.field("label").type)
    assert pa.types.is_string(schema.field("note").type) or pa.types.is_large_string(schema.field("note").type)


def _completeness_job(data: Path, out: Path, batch_size: int) -> dict[str, Any]:
    return {
        "compute": {"progress_bar": False},
        "dataloaders": {"loaders": [{"name": "data", "type": "csv", "path": str(data), "batch_size": batch_size}]},
        "metrics": {
            "outputs": {"path": str(out)},
            "processors": [{"name": "completeness", "type": "completeness", "columns": {"input": ["value", "note"]}}],
        },
    }


def test_results_equal_a_single_batch(tmp_path: Path) -> None:
    """Completeness over batches of 10 rows equals completeness over one batch."""
    data = _write_csv(tmp_path / "data.csv", 25)

    run(_completeness_job(data, tmp_path / "batched.parquet", 10))
    run(_completeness_job(data, tmp_path / "single.parquet", 1000))

    assert pq.read_table(tmp_path / "batched.parquet").equals(pq.read_table(tmp_path / "single.parquet"))


def test_csv_and_images_read_through_the_storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With an S3 storage (served by a local folder), the CSV and the image it lists are read from the bucket."""
    bucket = tmp_path / "bucket"
    (bucket / "images").mkdir(parents=True)
    (bucket / "images" / "a.jpg").write_bytes(jpeg_bytes())
    pd.DataFrame({"image_path": ["a.jpg"]}).to_csv(bucket / "data.csv", index=False)
    monkeypatch.setattr(
        files_module, "get_s3_filesystem", lambda _: pafs.SubTreeFileSystem(str(bucket), pafs.LocalFileSystem())
    )
    storage = {"type": "s3", "bucket": "bucket", "endpoint": "http://localhost:9", "access_key": "k", "secret_key": "s"}
    loader = {
        "name": "data",
        "type": "csv",
        "path": "data.csv",
        "storage": storage,
        "decoders": [{"column": "image_path", "type": "image", "prefix": "images"}],
    }

    rows = pa.Table.from_batches(list(_selection(loader))).to_pydict()

    assert rows["image_path"] == [jpeg_bytes()]


def test_parquet_default_batch_size(tmp_path: Path) -> None:
    """A parquet loader without ``batch_size`` reads 10 000 rows per batch."""
    data = tmp_path / "data.parquet"
    pq.write_table(pa.table({"value": list(range(25_000))}), data)

    selection = _selection({"name": "data", "type": "parquet", "path": str(data)})

    assert [batch.num_rows for batch in selection] == [10_000, 10_000, 5_000]
