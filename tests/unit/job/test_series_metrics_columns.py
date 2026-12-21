"""Metrics on a series selection read the scalar columns of the Samples, never the channels.

A channel holds the values of a whole Sample: Completeness would count
Samples, not steps. A channel named in ``columns.input`` of a metrics
processor stops the job at startup; a pattern or an empty ``input`` skips
the channels with one warning. The per-batch estimations of
Representativeness are refused on a series loader, since a batch holds whole
Series.
"""

import logging
from pathlib import Path
import re

from dqm_ml_job.cli import run
import pyarrow.parquet as pq
import pytest
from tests.utils.series import series_job, steps_table, write_steps


@pytest.fixture
def data(tmp_path: Path) -> Path:
    """Series ``a`` (8 steps) and ``b`` (4 steps)."""
    return write_steps(tmp_path / "steps.parquet", steps_table({"a": 8, "b": 4}))


def test_channel_named_stops_at_startup(data: Path, tmp_path: Path) -> None:
    """A channel named in ``columns.input`` stops the job: a separate job on the step rows, or the Series Features."""
    metrics = [{"name": "complete", "type": "completeness", "columns": {"input": ["x", "kind"]}}]

    with pytest.raises(
        ValueError,
        match=re.escape(
            "[complete] columns.input names 'x', a channel of series loader 'rec': on a series selection a channel "
            "holds the values of a whole Sample, not one value per row. A job with a series loader refuses it for "
            "every loader: run this metric on the step rows in a separate job, with a loader without series:, or on "
            "the Series Features"
        ),
    ):
        run(series_job(data, tmp_path, metrics=metrics))


@pytest.mark.parametrize("inputs", [[], ["*"]])
def test_patterns_skip_channels(
    data: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture, inputs: list[str]
) -> None:
    """An empty ``input`` or a pattern reads the scalar columns only, with one warning naming the channels."""
    metrics = [{"name": "complete", "type": "completeness", "columns": {"input": inputs}}]

    with caplog.at_level(logging.WARNING):
        run(series_job(data, tmp_path, metrics=metrics))

    table = pq.read_table(tmp_path / "metrics.parquet")
    assert "completeness_kind" in table.column_names
    assert not {"completeness_x", "completeness_y"} & set(table.column_names)
    warnings = [r.getMessage() for r in caplog.records if "left out" in r.getMessage() and "channel" in r.getMessage()]
    assert warnings == [
        (
            "[complete] channel columns ['x', 'y'] left out: on a series selection they hold the values of whole "
            "Samples; metrics read the scalar columns"
        )
    ]


@pytest.mark.parametrize("estimation", ["per_batch", "from_first_batch"])
def test_per_batch_representativeness_refused(data: Path, tmp_path: Path, estimation: str) -> None:
    """``per_batch`` and ``from_first_batch`` stop the job on a series loader."""
    metrics = [
        {
            "name": "repr",
            "type": "representativeness",
            "columns": {"input": ["t_step"]},
            "distribution": "normal",
            "mean_std_estimation": estimation,
        }
    ]

    with pytest.raises(ValueError, match=re.escape(f"[repr] mean_std_estimation: {estimation} on series loader 'rec'")):
        run(series_job(data, tmp_path, metrics=metrics))


def test_representativeness_from_all_data_runs(data: Path, tmp_path: Path) -> None:
    """The default estimation runs on a scalar column of the Samples."""
    metrics = [
        {"name": "repr", "type": "representativeness", "columns": {"input": ["t_step"]}, "distribution": "normal"}
    ]

    run(series_job(data, tmp_path, metrics=metrics))

    assert pq.read_table(tmp_path / "metrics.parquet").num_rows == 1
