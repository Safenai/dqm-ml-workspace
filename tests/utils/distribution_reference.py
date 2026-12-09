"""Data and job configs for the ``distribution`` processor tests.

The ``distribution`` metrics processor computes histograms and the job
writes them to ``metrics.outputs``. The builders return plain config dicts,
run through a YAML file by the end-to-end tests.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from tests.utils.seeds import get_test_seed

COMPUTE = {"log_level": "warning", "progress_bar": False, "threads": 2, "seed": 42}
N_ROWS = 5000


def write_reference_data(path: Path) -> Path:
    """Write a small two-column dataset with some nulls and out-of-range values.

    Args:
        path: Parquet file to write.

    Returns:
        The written path.
    """
    rng = np.random.default_rng(get_test_seed())
    age = rng.normal(45.0, 12.0, N_ROWS)
    income = rng.uniform(0.0, 200000.0, N_ROWS)
    age_values: list[float | None] = age.tolist()
    for i in range(0, N_ROWS, 250):
        age_values[i] = None
    pq.write_table(pa.table({"age": pa.array(age_values, type=pa.float64()), "income": income}), path)
    return path


def write_target_data(path: Path) -> Path:
    """Write a two-selection target: ``same`` (reference distributions) and ``shifted`` (age + 12).

    Args:
        path: Parquet file to write.

    Returns:
        The written path.
    """
    rng = np.random.default_rng(get_test_seed() + 1)
    n = 800
    same_age = rng.normal(45.0, 12.0, n)
    shifted_age = rng.normal(57.0, 12.0, n)
    income = rng.uniform(0.0, 200000.0, 2 * n)
    pq.write_table(
        pa.table(
            {
                "age": np.concatenate([same_age, shifted_age]),
                "income": income,
                "source": ["same"] * n + ["shifted"] * n,
            }
        ),
        path,
    )
    return path


def producer() -> dict[str, Any]:
    """Build the distribution processor config.

    Returns:
        The processor config.
    """
    return {
        "name": "reference_hist",
        "type": "distribution",
        "columns": {"input": ["age", "income"]},
        "histogram": {
            "bins": 20,
            "ranges": [
                {"column": "age", "min": 18.0, "max": 80.0},
                {"column": "income", "min": 0.0, "max": 200000.0},
            ],
        },
    }


def loader(name: str, path: Path, split: bool = False) -> dict[str, Any]:
    """Build a parquet dataloader config, optionally split by ``source``.

    Args:
        name: Dataloader name.
        path: Parquet file to read.
        split: Whether to split the selections by ``source``.

    Returns:
        The dataloader config.
    """
    config: dict[str, Any] = {"name": name, "type": "parquet", "path": str(path), "batch_size": 700}
    if split:
        config["split"] = {"by": "source"}
    return config
