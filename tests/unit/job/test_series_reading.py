"""A loader with a ``series:`` block reads step rows; the job builds one Features row per Sample.

``sample: window`` cuts each Series into Windows of ``read_window`` steps,
side by side; a Series shorter than a Window and the steps left at its end
form no Sample and are counted. ``sample: series`` keeps each Series whole,
whatever its length: a Series longer than ``read_window`` waits until the
next reads complete it. Each Series must be contiguous, is sorted by its
timestep, and its steps must be regular. The counts go to the metrics
output, under ``series_*`` columns.
"""

from datetime import datetime, timedelta
import json
import logging
from pathlib import Path
import re

from dqm_ml_job.cli import run
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import ValidationError
import pytest
from tests.utils.series import features, series_block, series_counts, series_job, steps_table, write_steps


def test_windows_side_by_side(tmp_path: Path) -> None:
    """Windows of ``read_window`` steps, Series id first, values in timestep order; steps left out counted."""
    table = steps_table({"a": 9, "b": 4, "c": 3})
    data = write_steps(tmp_path / "steps.parquet", table)

    run(series_job(data, tmp_path))

    out = features(tmp_path)
    assert out.column_names[0] == "sid"
    assert out.column("sid").to_pylist() == ["a", "a", "b"]
    assert out.column("y").to_pylist() == [[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0], [0.0, 1.0, 2.0, 3.0]]
    assert out.schema.field("x").type == pa.list_(pa.float64(), 4)
    x = table.column("x").to_numpy()
    np.testing.assert_array_equal(out.column("x")[1].values.to_numpy(), x[4:8])
    assert out.column("t_step").to_pylist() == [1.0, 1.0, 1.0]
    assert "t" not in out.column_names
    assert out.column("kind").to_pylist() == ["k0", "k0", "k1"]
    assert series_counts(tmp_path) == {
        "series_read": 3,
        "series_samples": 3,
        "series_reordered": 0,
        "series_longest": 9,
        "series_samples_dropped": 0,
        "series_short": 1,
        "series_short_steps": 3,
        "series_leftover_steps": 1,
    }


def test_windows_report_left_out_steps(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Steps that form no Window are reported in a warning."""
    data = write_steps(tmp_path / "steps.parquet", steps_table({"a": 9, "b": 3}))

    with caplog.at_level(logging.WARNING):
        run(series_job(data, tmp_path))

    assert "1 Series shorter than a Window (3 steps) form no Sample" in caplog.text
    assert "1 steps left at the end of Series form no Window" in caplog.text


def test_whole_series_of_varied_length(tmp_path: Path) -> None:
    """``sample: series``: one row per Series, nothing dropped, Series longer than ``read_window`` included."""
    table = steps_table({"a": 3, "b": 10, "c": 25, "d": 1})
    data = write_steps(tmp_path / "steps.parquet", table)

    run(series_job(data, tmp_path, series_block(sample="series", read_window=4)))

    out = features(tmp_path)
    assert out.column("sid").to_pylist() == ["a", "b", "c", "d"]
    assert out.column("t_length").to_pylist() == [3, 10, 25, 1]
    assert out.schema.field("y").type == pa.large_list(pa.float64())
    assert out.column("y")[2].as_py() == [float(i) for i in range(25)]
    np.testing.assert_array_equal(out.column("x")[2].values.to_numpy(), table.column("x").to_numpy()[13:38])
    assert out.column("t_step").to_pylist() == [1.0, 1.0, 1.0, None]
    counts = series_counts(tmp_path)
    assert counts["series_samples"] == 4
    assert counts["series_longest"] == 25
    assert "series_short" not in counts


@pytest.mark.parametrize("read_window", [2, 7, 1000])
def test_whole_series_do_not_depend_on_read_window(tmp_path: Path, read_window: int) -> None:
    """``sample: series``: the same Samples whatever the read size, a Series spanning several reads included."""
    data = write_steps(tmp_path / "steps.parquet", steps_table({"a": 3, "b": 10, "c": 25}))
    reference = tmp_path / "reference"
    reference.mkdir()
    run(series_job(data, reference, series_block(sample="series", read_window=100)))

    run(series_job(data, tmp_path, series_block(sample="series", read_window=read_window)))

    assert features(tmp_path).equals(features(reference))
    assert series_counts(tmp_path) == series_counts(reference)


def test_series_rows_must_be_contiguous(tmp_path: Path) -> None:
    """A Series coming back after another stops the job, advising to sort the data once."""
    table = pa.concat_tables([steps_table({"a": 4}), steps_table({"b": 4}), steps_table({"a": 4})])
    data = write_steps(tmp_path / "steps.parquet", table)

    with pytest.raises(
        ValueError,
        match=re.escape(
            "[rec] series 'a' comes back after other Series: rows of a Series must be contiguous; "
            "sort the data by sid, t once before DQM-ML"
        ),
    ):
        run(series_job(data, tmp_path, series_block(read_window=2)))


def test_unsorted_series_sorted_and_counted(tmp_path: Path) -> None:
    """Each Series is sorted by its timestep; the reordered Series are counted."""
    table = steps_table({"a": 8, "b": 4})
    order = [7, 6, 5, 4, 3, 2, 1, 0, 8, 9, 10, 11]
    data = write_steps(tmp_path / "steps.parquet", table.take(order))

    run(series_job(data, tmp_path))

    out = features(tmp_path)
    assert out.column("y").to_pylist() == [[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0], [0.0, 1.0, 2.0, 3.0]]
    assert series_counts(tmp_path)["series_reordered"] == 1


def test_repeated_timestep_stops(tmp_path: Path) -> None:
    """Two steps of a Series at one timestep stop the job, naming the Series and the timestep."""
    table = steps_table({"a": 4})
    table = table.set_column(1, "t", pa.array([0, 1, 1, 2], pa.int64()))
    data = write_steps(tmp_path / "steps.parquet", table)

    with pytest.raises(ValueError, match=re.escape("[rec] series 'a': timestep 1 of 't' is repeated")):
        run(series_job(data, tmp_path))


def test_irregular_step_stops(tmp_path: Path) -> None:
    """A missing row breaks the regular steps: the job stops with the step expected and the step found."""
    table = steps_table({"a": 6})
    table = table.set_column(1, "t", pa.array([0, 2, 4, 8, 10, 12], pa.int64()))
    data = write_steps(tmp_path / "steps.parquet", table)

    with pytest.raises(ValueError, match="are not regular") as error:
        run(series_job(data, tmp_path))

    assert str(error.value) == (
        "[rec] series 'a': steps of 't' are not regular: 2 expected (first step), 4 found at timestep 8 "
        "(step 3 of the Series). A missing row breaks the regular steps; an id reused for several recordings "
        "too. Run Completeness on the step rows for the full counts, and fill the missing data before DQM-ML."
    )


def test_float_steps_at_float_precision(tmp_path: Path) -> None:
    """Float timesteps 0.1 apart are regular, although their differences are not exactly equal."""
    table = steps_table({"a": 8})
    table = table.set_column(1, "t", pa.array([i * 0.1 for i in range(8)], pa.float64()))
    data = write_steps(tmp_path / "steps.parquet", table)

    run(series_job(data, tmp_path))

    assert features(tmp_path).column("t_step").to_pylist() == pytest.approx([0.1, 0.1])


def test_timestamp_step_in_seconds(tmp_path: Path) -> None:
    """Timestamps 500 ms apart give a step of 0.5 (seconds)."""
    table = steps_table({"a": 4})
    start = datetime(2026, 1, 1)
    times = [start + timedelta(milliseconds=500 * i) for i in range(4)]
    table = table.set_column(1, "t", pa.array(times, pa.timestamp("ms")))
    data = write_steps(tmp_path / "steps.parquet", table)

    run(series_job(data, tmp_path))

    assert features(tmp_path).column("t_step").to_pylist() == [0.5]


def test_null_series_id_stops(tmp_path: Path) -> None:
    """A step row without its Series id stops the job, naming the column and the batch."""
    table = steps_table({"a": 4})
    table = table.set_column(0, "sid", pa.array(["a", None, "a", "a"]))
    data = write_steps(tmp_path / "steps.parquet", table)

    with pytest.raises(ValueError, match=re.escape("[rec] series_id_column 'sid' has a null value in batch 1")):
        run(series_job(data, tmp_path))


def test_attribute_one_value_per_series(tmp_path: Path) -> None:
    """A column read beside the channels holds one value per Series; one that varies stops the job."""
    table = steps_table({"a": 4, "b": 4})
    table = table.set_column(4, "kind", pa.array(["k0"] * 4 + ["k1", "k1", "k2", "k1"]))
    data = write_steps(tmp_path / "steps.parquet", table)

    with pytest.raises(ValueError, match=re.escape("[rec] series 'b': column 'kind' varies inside the Series")):
        run(series_job(data, tmp_path))


def test_channel_must_be_numeric(tmp_path: Path) -> None:
    """A channel holding text stops the job, naming it."""
    data = write_steps(tmp_path / "steps.parquet", steps_table({"a": 4}))

    with pytest.raises(ValueError, match=re.escape("[rec] channel 'kind' has type string")):
        run(series_job(data, tmp_path, series_block(channels=["x", "kind"]), metrics=[]))


def test_missing_series_column_stops_at_startup(tmp_path: Path) -> None:
    """A Series column absent from the data stops the job before any read."""
    data = write_steps(tmp_path / "steps.parquet", steps_table({"a": 4}))

    with pytest.raises(ValueError, match=re.escape("[rec] series channel 'speed' is not in the data")):
        run(series_job(data, tmp_path, series_block(channels=["x", "speed"])))


def test_series_id_is_the_id_column(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """No id warning on a series loader; the output metadata maps the loader to its Series id column."""
    data = write_steps(tmp_path / "steps.parquet", steps_table({"a": 4}))

    with caplog.at_level(logging.WARNING):
        run(series_job(data, tmp_path))

    assert "id_column" not in caplog.text
    metadata = pq.read_schema(tmp_path / "features.parquet").metadata
    assert json.loads(metadata[b"dqm_ml.id_columns"]) == {"rec": "sid"}


def test_id_column_false_accepted(tmp_path: Path) -> None:
    """``id_column: false`` runs on a series loader; the rows still carry the Series id."""
    data = write_steps(tmp_path / "steps.parquet", steps_table({"a": 4}))

    run(series_job(data, tmp_path, id_column=False))

    assert features(tmp_path).column("sid").to_pylist() == ["a"]


def test_id_column_refused(tmp_path: Path) -> None:
    """``id_column: <column>`` on a series loader stops the job: the Samples carry the Series id."""
    data = write_steps(tmp_path / "steps.parquet", steps_table({"a": 4}))

    with pytest.raises(ValidationError, match="the Features rows are Samples and carry the Series id"):
        run(series_job(data, tmp_path, id_column="sid"))


def test_batch_size_refused(tmp_path: Path) -> None:
    """``batch_size`` on a series loader stops the job, pointing to ``read_window``."""
    data = write_steps(tmp_path / "steps.parquet", steps_table({"a": 4}))

    with pytest.raises(ValidationError, match=re.escape("each read is series.read_window rows; remove batch_size")):
        run(series_job(data, tmp_path, batch_size=100))


@pytest.mark.parametrize(
    ("block", "message"),
    [
        (series_block(read_window=1), "greater than or equal to 2"),
        ({k: v for k, v in series_block().items() if k != "sample"}, "sample"),
        (series_block(channels=[]), "at least 1 item"),
        (series_block(channels=["x*"]), "channels are column names, not patterns"),
        (series_block(channels=["x", "t"]), "channel 't' is the series_id_column or the timestep_column"),
    ],
)
def test_series_block_errors(tmp_path: Path, block: dict[str, object], message: str) -> None:
    """An invalid ``series:`` block stops the job before reading."""
    data = write_steps(tmp_path / "steps.parquet", steps_table({"a": 4}))

    with pytest.raises(ValidationError, match=re.escape(message)):
        run(series_job(data, tmp_path, block))


def test_series_processor_name_reserved(tmp_path: Path) -> None:
    """A processor named ``series`` stops a job with a series loader: the counts are written under that name."""
    data = write_steps(tmp_path / "steps.parquet", steps_table({"a": 4}))
    metrics = [{"name": "series", "type": "completeness", "columns": {"input": ["kind"]}}]

    with pytest.raises(ValueError, match="processor name 'series' is reserved in a job with a series loader"):
        run(series_job(data, tmp_path, metrics=metrics))


def test_split_selections_read_separately(tmp_path: Path) -> None:
    """With a split, each selection builds its own Series and reports its own counts."""
    data = write_steps(tmp_path / "steps.parquet", steps_table({"a": 4, "b": 8, "c": 4}))

    run(series_job(data, tmp_path, split={"by": "kind"}))

    out = features(tmp_path)
    rows = sorted(zip(out.column("selection").to_pylist(), out.column("sid").to_pylist(), strict=True))
    assert rows == [("rec_k0", "a"), ("rec_k0", "c"), ("rec_k1", "b"), ("rec_k1", "b")]
    metrics = pq.read_table(tmp_path / "metrics.parquet")
    assert dict(
        zip(metrics.column("selection").to_pylist(), metrics.column("series_samples").to_pylist(), strict=True)
    ) == {"rec_k0": 2, "rec_k1": 2}
