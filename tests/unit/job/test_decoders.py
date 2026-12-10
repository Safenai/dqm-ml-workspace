"""Loader ``decoders``: accepted settings and the errors raised at startup.

Each config error case is a full job config run through the job entry; the
data file does not exist, so a case passing the startup checks would fail on
reading it instead. A decoder column absent from the data is checked when the
loader opens its files, before any row is read.
"""

import logging
from pathlib import Path
from typing import Any

from dqm_ml_job.cli import run
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tests.utils.images import jpeg_bytes

MISSING_DATA = "does_not_exist.parquet"


def _job(
    data: str,
    out: str,
    decoders: list[dict[str, Any]] | None = None,
    weights: Any = None,
    **loader_keys: Any,
) -> dict[str, Any]:
    loader: dict[str, Any] = {"name": "images", "type": "parquet", "path": data, **loader_keys}
    if decoders is not None:
        loader["decoders"] = decoders
    processor: dict[str, Any] = {
        "name": "visual",
        "type": "image_features",
        "features": ["luminosity"],
        "columns": {"input": ["image_*"]},
    }
    if weights is not None:
        processor["luminosity_weights"] = weights
    return {
        "compute": {"progress_bar": False},
        "dataloaders": {"loaders": [loader]},
        "features": {"outputs": {"path": out}, "processors": [processor]},
    }


def _grey(column: str = "image_path") -> list[dict[str, Any]]:
    return [{"column": column, "type": "image", "mode": "L"}]


REJECTED: dict[str, tuple[dict[str, Any], str]] = {
    "leftover_sample_path": (
        _job(MISSING_DATA, "out.parquet", sample_path=[{"column": "image_path"}]),
        r"sample_path\s+Extra inputs are not permitted",
    ),
    "unknown_type": (
        _job(MISSING_DATA, "out.parquet", [{"column": "image_path", "type": "audio"}]),
        r"Input should be 'image'",
    ),
    "unknown_mode": (
        _job(MISSING_DATA, "out.parquet", [{"column": "image_path", "type": "image", "mode": "CMYK"}]),
        r"Input should be 'RGB' or 'L'",
    ),
    "same_column_twice": (
        _job(MISSING_DATA, "out.parquet", [{"column": "image_path", "type": "image"}] * 2),
        r"column 'image_path' has more than one decoder",
    ),
    "grey_with_bt601": (
        _job(MISSING_DATA, "out.parquet", _grey(), "bt601"),
        (
            r"loader 'images' decodes column 'image_path' with mode: L, read by image_features processor 'visual' "
            r"with luminosity_weights bt601: the decoder already converted to grey with BT\.709; "
            r"remove `mode: L` or `luminosity_weights`"
        ),
    ),
    "grey_with_custom_weights": (
        _job(MISSING_DATA, "out.parquet", _grey(), [0.3, 0.6, 0.1]),
        r"luminosity_weights \(0\.3, 0\.6, 0\.1\)",
    ),
}


@pytest.mark.parametrize("case", sorted(REJECTED))
def test_rejected_before_reading_data(case: str) -> None:
    """The job stops at startup with a message naming the accepted values or the fix."""
    config, message = REJECTED[case]

    with pytest.raises(ValueError, match=message):
        run(config)


@pytest.fixture
def image_paths(tmp_path: Path) -> Path:
    """A parquet with two image paths relative to ``tmp_path``."""
    (tmp_path / "a.jpg").write_bytes(jpeg_bytes())
    (tmp_path / "b.jpg").write_bytes(jpeg_bytes())
    path = tmp_path / "data.parquet"
    pq.write_table(pa.table({"image_path": ["a.jpg", "b.jpg"]}), path)
    return path


@pytest.mark.parametrize("weights", [None, "bt709", [0.2126, 0.7152, 0.0722]])
def test_grey_decoder_runs_with_bt709(image_paths: Path, tmp_path: Path, weights: Any) -> None:
    """``mode: L`` is accepted when image_features keeps BT.709, the weights the decoder used."""
    out = tmp_path / "features.parquet"
    decoders = [{"column": "image_path", "type": "image", "prefix": str(tmp_path), "mode": "L"}]

    run(_job(str(image_paths), str(out), decoders, weights))

    assert pq.read_table(out).num_rows == 2


def test_grey_decoder_on_another_column_allows_other_weights(tmp_path: Path) -> None:
    """The check concerns only the columns the processor reads."""
    (tmp_path / "a.jpg").write_bytes(jpeg_bytes())
    (tmp_path / "b.jpg").write_bytes(jpeg_bytes())
    data = tmp_path / "data.parquet"
    pq.write_table(pa.table({"image_path": ["a.jpg", "b.jpg"], "other": ["a.jpg", "b.jpg"]}), data)
    out = tmp_path / "features.parquet"
    decoders = [
        {"column": "image_path", "type": "image", "prefix": str(tmp_path)},
        {"column": "other", "type": "image", "prefix": str(tmp_path), "mode": "L"},
    ]

    run(_job(str(data), str(out), decoders, "bt601"))

    assert pq.read_table(out).num_rows == 2


def _paths_table(column: str = "image_path") -> pa.Table:
    return pa.table({column: ["a.jpg", "b.jpg"]})


@pytest.mark.parametrize("loader_type", ["parquet", "csv"])
def test_decoder_column_absent_stops_the_job(tmp_path: Path, loader_type: str) -> None:
    """A decoder on a column the data lacks stops the job before any row is read."""
    data = tmp_path / f"data.{loader_type}"
    if loader_type == "csv":
        _paths_table().to_pandas().to_csv(data, index=False)
    else:
        pq.write_table(_paths_table(), data)
    out = tmp_path / "features.parquet"
    decoders = [{"column": "image_pth", "type": "image", "prefix": str(tmp_path)}]

    job = _job(str(data), str(out), decoders, type=loader_type)
    with pytest.raises(
        ValueError,
        match=(
            r"\[images\] decoder column 'image_pth' not found in .*data\.(parquet|csv) "
            r"\(did you mean 'image_path'\?\); available columns: image_path"
        ),
    ):
        run(job)

    assert not out.exists()


def test_decoder_column_absent_from_one_file_names_it(tmp_path: Path) -> None:
    """In a folder of parquet files, the file lacking the decoder column is named."""
    folder = tmp_path / "data"
    folder.mkdir()
    pq.write_table(_paths_table(), folder / "part-1.parquet")
    pq.write_table(_paths_table("path"), folder / "part-2.parquet")
    decoders = [{"column": "image_path", "type": "image", "prefix": str(tmp_path)}]

    job = _job(str(folder), str(tmp_path / "features.parquet"), decoders)
    with pytest.raises(ValueError, match=r"decoder column 'image_path' not found in .*part-2\.parquet"):
        run(job)


def test_missing_file_skipped_but_absent_decoder_column_stops(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """``silent_fail`` skips a missing data file, not a present file lacking a decoder column."""
    data = tmp_path / "data.parquet"
    pq.write_table(_paths_table("path"), data)
    decoders = [{"column": "image_path", "type": "image", "prefix": str(tmp_path)}]
    config = _job(str(data), str(tmp_path / "features.parquet"), decoders)
    absent = {**config["dataloaders"]["loaders"][0], "name": "absent", "path": str(tmp_path / "nothing.parquet")}
    config["dataloaders"]["loaders"].insert(0, absent)
    config["errors"] = {"tabular": {"on_file_not_found": "silent_fail"}}

    with caplog.at_level(logging.WARNING), pytest.raises(ValueError, match=r"\[images\] decoder column 'image_path'"):
        run(config)

    assert "[absent] data file not found, loader skipped" in caplog.text
