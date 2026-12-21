"""Number of bins of each column in a ``distribution`` job.

A ``{column, min, max}`` entry of ``histogram.ranges`` may set its own
``bins``; the other ``min``/``max`` entries take ``histogram.bins``. The
written ``{column}_hist_edges`` and ``{column}_hist_counts`` follow. ``bins``
next to ``edges`` in one entry, ``histogram.bins`` missing for an entry
without its own ``bins``, or ``histogram.bins`` read by no entry stop the
job at startup, naming the columns.
"""

from pathlib import Path
from typing import Any

from dqm_ml_job.cli import run
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tests.utils.seeds import get_test_seed

ROWS = 500
CONTRAST_EDGES = [0.0, 0.2, 0.6, 1.0]


@pytest.fixture
def data(tmp_path: Path) -> Path:
    """``brightness`` and ``contrast`` in ``[0, 1]``, ``width`` in ``[0, 4096]``."""
    rng = np.random.default_rng(get_test_seed())
    columns = {
        "id": range(ROWS),
        "brightness": rng.uniform(0.0, 1.0, ROWS),
        "width": rng.uniform(0.0, 4096.0, ROWS),
        "contrast": rng.uniform(0.0, 1.0, ROWS),
    }
    path = tmp_path / "data.parquet"
    pq.write_table(pa.table(columns), path)
    return path


def _job(data: Path | str, out: Path | str, histogram: dict[str, Any]) -> dict[str, Any]:
    columns = [r["column"] for r in histogram["ranges"]]
    processor = {"name": "hist", "type": "distribution", "columns": {"input": columns}, "histogram": histogram}
    loader = {"name": "d", "type": "parquet", "path": str(data), "batch_size": 200, "id_column": "id"}
    return {
        "compute": {"progress_bar": False, "seed": 42},
        "dataloaders": {"loaders": [loader]},
        "metrics": {"outputs": {"path": str(out)}, "processors": [processor]},
    }


def test_entry_bins_override_the_default(data: Path, tmp_path: Path) -> None:
    """``width`` gets its own 64 bins; ``brightness`` keeps ``histogram.bins``; ``contrast`` keeps its edges."""
    out = tmp_path / "metrics.parquet"
    histogram = {
        "bins": 10,
        "ranges": [
            {"column": "brightness", "min": 0.0, "max": 1.0},
            {"column": "width", "min": 0, "max": 4096, "bins": 64},
            {"column": "contrast", "edges": CONTRAST_EDGES},
        ],
    }
    run(_job(data, out, histogram))

    (row,) = pq.read_table(out).to_pylist()
    np.testing.assert_allclose(row["brightness_hist_edges"], np.linspace(0.0, 1.0, 11))
    np.testing.assert_allclose(row["width_hist_edges"], np.linspace(0.0, 4096.0, 65))
    assert row["contrast_hist_edges"] == CONTRAST_EDGES
    assert [len(row[f"{c}_hist_counts"]) for c in ("brightness", "width", "contrast")] == [10, 64, 3]
    assert sum(row["width_hist_counts"]) == ROWS


def test_every_range_with_its_own_bins(data: Path, tmp_path: Path) -> None:
    """Without ``histogram.bins``, each ``min``/``max`` entry uses its own ``bins``."""
    out = tmp_path / "metrics.parquet"
    histogram = {
        "ranges": [
            {"column": "brightness", "min": 0.0, "max": 1.0, "bins": 4},
            {"column": "width", "min": 0, "max": 4096, "bins": 32},
        ]
    }
    run(_job(data, out, histogram))

    (row,) = pq.read_table(out).to_pylist()
    assert row["brightness_hist_edges"] == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert len(row["width_hist_counts"]) == 32


REJECTED: dict[str, tuple[dict[str, Any], str]] = {
    "bins_with_edges": (
        {"bins": 10, "ranges": [{"column": "contrast", "edges": CONTRAST_EDGES, "bins": 5}]},
        r"column 'contrast' gives both 'edges' and 'bins'",
    ),
    "default_bins_missing": (
        {
            "ranges": [
                {"column": "brightness", "min": 0.0, "max": 1.0},
                {"column": "width", "min": 0, "max": 4096, "bins": 64},
            ]
        },
        r"histogram.bins is required: column\(s\) \['brightness'\]",
    ),
    "default_bins_unused": (
        {
            "bins": 10,
            "ranges": [
                {"column": "width", "min": 0, "max": 4096, "bins": 64},
                {"column": "contrast", "edges": CONTRAST_EDGES},
            ],
        },
        r"histogram.bins is only read .*\['width', 'contrast'\]\): remove it",
    ),
    "entry_bins_not_positive": (
        {"ranges": [{"column": "width", "min": 0, "max": 4096, "bins": 0}]},
        r"bins\s+Input should be greater than 0",
    ),
}


@pytest.mark.parametrize("case", list(REJECTED))
def test_rejected_before_reading_data(case: str) -> None:
    """The job stops at startup (the data file does not exist) with a message naming the columns."""
    histogram, message = REJECTED[case]
    with pytest.raises(ValueError, match=message):
        run(_job("does_not_exist.parquet", "out.parquet", histogram))
