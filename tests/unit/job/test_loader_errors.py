"""Loaders follow the ``errors`` policies when a file cannot be read.

A missing image file or data file follows ``errors.tabular.on_file_not_found``
(``fail_fast`` by default): ``fail_fast`` stops the job with the path,
``silent_fail`` logs a warning and goes on (a null image, or the loader
skipped).
"""

import logging
from pathlib import Path
from typing import Any

from dqm_ml_job.cli import run
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tests.utils.images import jpeg_bytes


def _write_paths(folder: Path, loader_type: str) -> Path:
    """Two image paths, the second one missing, in a data file of ``loader_type``."""
    (folder / "present.jpg").write_bytes(jpeg_bytes())
    table = pa.table({"image_path": ["present.jpg", "missing.jpg"], "value": [1.0, 2.0]})
    if loader_type == "csv":
        path = folder / "data.csv"
        table.to_pandas().to_csv(path, index=False)
    else:
        path = folder / "data.parquet"
        pq.write_table(table, path)
    return path


def _job(data: str, loader_type: str, out: Path, folder: Path, errors: dict[str, Any] | None) -> dict[str, Any]:
    config: dict[str, Any] = {
        "compute": {"progress_bar": False},
        "dataloaders": {
            "loaders": [
                {
                    "name": "images",
                    "type": loader_type,
                    "path": data,
                    "decoders": [{"column": "image_path", "type": "image", "prefix": str(folder)}],
                }
            ]
        },
        "features": {
            "outputs": {"path": str(out)},
            "processors": [
                {
                    "name": "visual",
                    "type": "image_features",
                    "features": ["luminosity"],
                    "columns": {"input": ["image_path"]},
                }
            ],
        },
    }
    if errors is not None:
        config["errors"] = errors
    return config


LOADER_TYPES = ["parquet", "csv"]


@pytest.mark.parametrize("loader_type", LOADER_TYPES)
@pytest.mark.parametrize("errors", [None, {"tabular": {"on_file_not_found": "fail_fast"}}], ids=["default", "set"])
def test_missing_image_fail_fast(tmp_path: Path, loader_type: str, errors: dict[str, Any] | None) -> None:
    """A missing image file stops the job, naming the file (the default policy)."""
    data = _write_paths(tmp_path, loader_type)

    job = _job(str(data), loader_type, tmp_path / "out.parquet", tmp_path, errors)
    with pytest.raises(FileNotFoundError, match=r"image file not found: .*missing\.jpg"):
        run(job)


@pytest.mark.parametrize("loader_type", LOADER_TYPES)
def test_missing_image_silent_fail(tmp_path: Path, loader_type: str, caplog: pytest.LogCaptureFixture) -> None:
    """With ``silent_fail`` the missing image gives a null feature and a warning naming the file."""
    data = _write_paths(tmp_path, loader_type)
    out = tmp_path / "out.parquet"
    errors = {"tabular": {"on_file_not_found": "silent_fail"}}

    with caplog.at_level(logging.WARNING):
        run(_job(str(data), loader_type, out, tmp_path, errors))

    values = pd.read_parquet(out)["image_path_luminosity"]
    assert values.notna().tolist() == [True, False]
    assert "missing.jpg" in caplog.text


@pytest.mark.parametrize("loader_type", LOADER_TYPES)
def test_missing_data_file_fail_fast(tmp_path: Path, loader_type: str) -> None:
    """A data file that does not exist stops the job, naming the loader and the path."""
    missing = str(tmp_path / f"nothing.{loader_type}")

    job = _job(missing, loader_type, tmp_path / "out.parquet", tmp_path, None)
    with pytest.raises(FileNotFoundError, match=r"\[images\] data file not found: .*nothing"):
        run(job)


@pytest.mark.parametrize("loader_type", LOADER_TYPES)
def test_missing_data_file_silent_fail(tmp_path: Path, loader_type: str, caplog: pytest.LogCaptureFixture) -> None:
    """With ``silent_fail`` the loader is skipped with a warning; the other loaders still run."""
    data = _write_paths(tmp_path, loader_type)
    config = _job(str(data), loader_type, tmp_path / "out.parquet", tmp_path, None)
    missing = {**config["dataloaders"]["loaders"][0], "name": "absent", "path": str(tmp_path / "nothing")}
    config["dataloaders"]["loaders"].append(missing)
    config["errors"] = {"tabular": {"on_file_not_found": "silent_fail"}}

    with caplog.at_level(logging.WARNING):
        run(config)

    assert "[absent] data file not found, loader skipped" in caplog.text
    assert pd.read_parquet(tmp_path / "out.parquet")["image_path_luminosity"].notna().sum() == 1
