"""Step rows of Series written to Parquet, and jobs reading them with a ``series:`` block."""

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def steps_table(lengths: dict[str, int], seed: int = 0) -> pa.Table:
    """Step rows of Series ``id → length``: timestep 0, 1, ...; channel ``x`` random, ``y`` the timestep.

    Each Series also has ``kind``, one value per Series.
    """
    rng = np.random.default_rng(seed)
    ids: list[str] = []
    steps: list[int] = []
    kinds: list[str] = []
    for index, (name, length) in enumerate(lengths.items()):
        ids += [name] * length
        steps += list(range(length))
        kinds += [f"k{index % 2}"] * length
    return pa.table(
        {
            "sid": ids,
            "t": pa.array(steps, pa.int64()),
            "x": rng.normal(size=len(ids)),
            "y": pa.array(steps, pa.float64()),
            "kind": kinds,
        }
    )


def write_steps(path: Path, table: pa.Table) -> Path:
    """Write the step rows to ``path`` and return it."""
    pq.write_table(table, path)
    return path


def series_block(**overrides: Any) -> dict[str, Any]:
    """A ``series:`` block on ``sid``, ``t``, channels ``x`` and ``y``, Windows of 4 steps."""
    block: dict[str, Any] = {
        "series_id_column": "sid",
        "timestep_column": "t",
        "channels": ["x", "y"],
        "read_window": 4,
        "sample": "window",
    }
    block.update(overrides)
    return block


def series_job(
    data: Path,
    out: Path,
    series: dict[str, Any] | None = None,
    metrics: list[dict[str, Any]] | None = None,
    **loader: Any,
) -> dict[str, Any]:
    """A job reading ``data`` as Series, writing its features output and metrics output into ``out``."""
    return {
        "compute": {"progress_bar": False},
        "dataloaders": {
            "loaders": [
                {"name": "rec", "type": "parquet", "path": str(data), "series": series or series_block(), **loader}
            ]
        },
        "features": {"outputs": {"path": str(out / "features.parquet")}},
        "metrics": {
            "outputs": {"path": str(out / "metrics.parquet")},
            "processors": metrics
            if metrics is not None
            else [{"name": "complete", "type": "completeness", "columns": {"input": ["kind"]}}],
        },
    }


def features(out: Path) -> pa.Table:
    """The features output of a job built by :func:`series_job`."""
    return pq.read_table(out / "features.parquet")


def series_counts(out: Path) -> dict[str, Any]:
    """The ``series_*`` columns of the metrics output (one selection)."""
    table = pq.read_table(out / "metrics.parquet")
    return {name: table.column(name)[0].as_py() for name in table.column_names if name.startswith("series_")}
