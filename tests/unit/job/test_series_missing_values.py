"""``series.missing_values``: a null or NaN in a channel stops the job, or leaves the Sample out.

``fail`` (the default) stops with a message naming the Series, the channel
and the timestep where the Sample starts; ``drop_sample`` leaves that Sample
out and counts it in ``series_samples_dropped``.
"""

import logging
from pathlib import Path
import re

from dqm_ml_job.cli import run
import numpy as np
import pyarrow as pa
import pytest
from tests.utils.series import features, series_block, series_counts, series_job, steps_table, write_steps


def _with_missing(tmp_path: Path) -> Path:
    """Series ``a`` (8 steps), a NaN in ``x`` at timestep 5; ``b`` (4 steps), a null in ``y``; ``c`` complete."""
    table = steps_table({"a": 8, "b": 4, "c": 4})
    x = table.column("x").to_numpy().copy()
    x[5] = np.nan
    y = table.column("y").to_pylist()
    y[9] = None
    table = table.set_column(2, "x", pa.array(x)).set_column(3, "y", pa.array(y, pa.float64()))
    return write_steps(tmp_path / "steps.parquet", table)


def test_fail_by_default(tmp_path: Path) -> None:
    """A missing value stops the job, naming the Series, the channel and the start of the Sample."""
    data = _with_missing(tmp_path)

    with pytest.raises(ValueError, match="has a missing value") as error:
        run(series_job(data, tmp_path))

    assert str(error.value) == (
        "[rec] series 'a': channel 'x' has a missing value in the Sample starting at timestep 4. Fill the "
        "missing data before DQM-ML, or set series.missing_values: drop_sample to leave such Samples out; run "
        "Completeness on the step rows to know how much is missing."
    )


def test_fail_on_whole_series(tmp_path: Path) -> None:
    """On whole Series, the Sample starts at the first timestep of the Series."""
    data = _with_missing(tmp_path)

    with pytest.raises(ValueError, match=re.escape("in the Sample starting at timestep 0")):
        run(series_job(data, tmp_path, series_block(sample="series", missing_values="fail")))


def test_drop_sample_windows(tmp_path: Path) -> None:
    """``drop_sample``: only the Windows holding a missing value are left out, and counted."""
    data = _with_missing(tmp_path)

    run(series_job(data, tmp_path, series_block(missing_values="drop_sample")))

    out = features(tmp_path)
    assert out.column("sid").to_pylist() == ["a", "c"]
    assert out.column("y").to_pylist() == [[0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0]]
    counts = series_counts(tmp_path)
    assert counts["series_samples"] == 2
    assert counts["series_samples_dropped"] == 2


def test_drop_sample_whole_series(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """``drop_sample`` on whole Series: a Series with a missing value is left out, counted and reported."""
    data = _with_missing(tmp_path)

    with caplog.at_level(logging.WARNING):
        run(series_job(data, tmp_path, series_block(sample="series", missing_values="drop_sample")))

    assert features(tmp_path).column("sid").to_pylist() == ["c"]
    assert series_counts(tmp_path)["series_samples_dropped"] == 2
    assert "2 Samples with missing values left out" in caplog.text
