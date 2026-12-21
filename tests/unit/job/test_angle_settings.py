"""What the ``angle`` settings do in a job, and the errors it raises.

- Behaviour: ``unit`` (degrees and radians give the same columns for the
  same angles), ``columns.input`` by name and by pattern with
  ``columns.exclude``, ``columns.prefix`` / ``suffix``, nulls kept null in
  the features output; on a series loader, a channel gives list columns of
  the Sample's list type.
- Errors: a missing or unknown ``unit``, no ``columns.input``, a column
  that is not numeric.
"""

import math
from pathlib import Path
from typing import Any

from dqm_ml_job.cli import run
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import ValidationError
import pytest
from tests.utils.series import features, series_block, series_job, steps_table, write_steps

DEGREES = [0.0, 90.0, 180.0, 359.0, 1.0]


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Headings in degrees and in radians, a wind direction with a null, and a label."""
    path = tmp_path_factory.mktemp("angle") / "angles.parquet"
    table = pa.table(
        {
            "id": list(range(len(DEGREES))),
            "heading_deg": DEGREES,
            "heading_rad": [math.radians(d) for d in DEGREES],
            "dir_wind": [10.0, None, 30.0, 40.0, 50.0],
            "dir_skip": [0.0] * len(DEGREES),
            "label": ["a", "b", "c", "d", "e"],
        }
    )
    pq.write_table(table, path)
    return path


def _config(data: Path, out: Path, *processors: dict[str, Any]) -> dict[str, Any]:
    return {
        "compute": {"progress_bar": False, "seed": 42},
        "dataloaders": {
            "loaders": [{"name": "d", "type": "parquet", "path": str(data), "batch_size": 2, "id_column": "id"}]
        },
        "features": {
            "outputs": {"path": str(out / "features_{}.parquet")},
            "processors": [{"type": "angle", **processor} for processor in processors],
        },
    }


def _features(out: Path) -> pa.Table:
    return pa.concat_tables([pq.read_table(p) for p in sorted(out.glob("features_*.parquet"))])


def test_unit_degrees_and_radians(data: Path, tmp_path: Path) -> None:
    """The same angles in degrees and in radians give the same sine and cosine."""
    run(
        _config(
            data,
            tmp_path,
            {"name": "deg", "columns": {"input": ["heading_deg"]}, "unit": "degrees"},
            {"name": "rad", "columns": {"input": ["heading_rad"]}, "unit": "radians"},
        )
    )
    table = _features(tmp_path)
    for output in ("sin", "cos"):
        np.testing.assert_allclose(
            table.column(f"heading_deg_{output}").to_numpy(), table.column(f"heading_rad_{output}").to_numpy()
        )
    np.testing.assert_allclose(table.column("heading_deg_sin").to_numpy()[:3], [0.0, 1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(table.column("heading_deg_cos").to_numpy()[:3], [1.0, 0.0, -1.0], atol=1e-12)


def test_wrong_unit_changes_the_values(data: Path, tmp_path: Path) -> None:
    """Degrees read as radians give other values, without any error: the unit is required."""
    run(_config(data, tmp_path, {"name": "rad", "columns": {"input": ["heading_deg"]}, "unit": "radians"}))
    assert _features(tmp_path).column("heading_deg_cos").to_pylist()[1] == pytest.approx(math.cos(90.0))


def test_pattern_input_with_exclude_and_nulls(data: Path, tmp_path: Path) -> None:
    """A pattern reads the matching columns but the excluded ones; a null angle stays null."""
    run(
        _config(
            data,
            tmp_path,
            {"name": "dirs", "columns": {"input": ["dir_*"], "exclude": ["dir_skip"]}, "unit": "degrees"},
        )
    )
    table = _features(tmp_path)
    assert "dir_wind_sin" in table.column_names
    assert "dir_wind_cos" in table.column_names
    assert not [c for c in table.column_names if c.startswith("dir_skip_")]
    assert table.column("dir_wind_sin").to_pylist()[1] is None
    assert table.column("dir_wind_cos").to_pylist()[1] is None
    assert table.column("dir_wind_cos").null_count == 1


def test_prefix_and_suffix(data: Path, tmp_path: Path) -> None:
    """``columns.prefix`` / ``suffix`` wrap each output name."""
    columns = {"input": ["heading_deg"], "prefix": "a_", "suffix": "_x"}
    run(_config(data, tmp_path, {"name": "deg", "columns": columns, "unit": "degrees"}))
    names = _features(tmp_path).column_names
    assert "a_heading_deg_sin_x" in names
    assert "a_heading_deg_cos_x" in names


@pytest.mark.parametrize(
    ("sample", "list_type"),
    [("window", pa.list_(pa.float64(), 4)), ("series", pa.large_list(pa.float64()))],
)
def test_channel_of_a_series_loader(tmp_path: Path, sample: str, list_type: pa.DataType) -> None:
    """A channel gives ``<channel>_sin`` / ``_cos`` lists of the channel's type, one per Sample, in step order."""
    data = write_steps(tmp_path / "steps.parquet", steps_table({"a": 8, "b": 5}))
    config = series_job(data, tmp_path, series_block(sample=sample))
    config["features"]["processors"] = [
        {"name": "angle", "type": "angle", "columns": {"input": ["y"]}, "unit": "degrees"}
    ]

    run(config)

    out = features(tmp_path)
    assert out.schema.field("y_sin").type == list_type
    assert out.schema.field("y_cos").type == list_type
    for steps, sin, cos in zip(
        out.column("y").to_pylist(), out.column("y_sin").to_pylist(), out.column("y_cos").to_pylist(), strict=True
    ):
        np.testing.assert_allclose(sin, np.sin(np.radians(steps)))
        np.testing.assert_allclose(cos, np.cos(np.radians(steps)))


@pytest.mark.parametrize(
    ("settings", "error", "match"),
    [
        ({"columns": {"input": ["heading_deg"]}}, ValidationError, r"unit\n  Field required"),
        ({"columns": {"input": ["heading_deg"]}, "unit": "grad"}, ValidationError, r"'degrees' or 'radians'"),
        ({"unit": "degrees"}, ValidationError, r"columns\n  Field required"),
        ({"columns": {"input": []}, "unit": "degrees"}, ValidationError, r"columns.input is required"),
        ({"columns": {"input": ["label"]}, "unit": "degrees"}, ValueError, r"'label' has Arrow type string"),
    ],
    ids=["no_unit", "unknown_unit", "no_columns", "empty_input", "string_column"],
)
def test_config_errors(
    data: Path, tmp_path: Path, settings: dict[str, Any], error: type[Exception], match: str
) -> None:
    """Each bad setting stops the job."""
    job_config = _config(data, tmp_path, {"name": "angle", **settings})
    with pytest.raises(error, match=match):
        run(job_config)
