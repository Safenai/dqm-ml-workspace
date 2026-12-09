"""What ``shannon-entropy`` measures in a ``representativeness`` job.

The entropy (natural log) is computed on the observed counts of the bins:
data spread over the bins scores high (at most ln(bins)), data concentrated
in a few bins scores low, whatever the target distribution.
"""

from pathlib import Path
from typing import Any

from dqm_ml_job.cli import run
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tests.utils.seeds import get_test_seed

ROWS = 2000
BINS = 10


@pytest.fixture
def data(tmp_path: Path) -> Path:
    """``spread`` follows the target; ``concentrated`` is 0 on 95% of its rows."""
    rng = np.random.default_rng(get_test_seed())
    concentrated = np.where(rng.random(ROWS) < 0.95, 0.0, rng.normal(0, 1, ROWS))
    spread = {"normal": rng.normal(0, 1, ROWS), "uniform": rng.uniform(0, 1, ROWS)}
    path = tmp_path / "data.parquet"
    pq.write_table(pa.table({"id": range(ROWS), "concentrated": concentrated, **spread}), path)
    return path


def _entropy(data: Path, out: Path, distribution: str) -> dict[str, float]:
    processor: dict[str, Any] = {
        "name": "repr",
        "type": "representativeness",
        "columns": {"input": ["concentrated", distribution]},
        "distribution": distribution,
        "metrics": ["shannon-entropy"],
        "histogram": {"bins": BINS},
    }
    loader = {"name": "d", "type": "parquet", "path": str(data), "batch_size": ROWS, "id_column": "id"}
    run(
        {
            "compute": {"progress_bar": False, "seed": 42},
            "dataloaders": {"loaders": [loader]},
            "metrics": {"outputs": {"path": str(out)}, "processors": [processor]},
        }
    )
    row = pq.read_table(out).to_pylist()[0]
    return {
        "concentrated": row["concentrated_shannon-entropy_entropy"],
        "spread": row[f"{distribution}_shannon-entropy_entropy"],
        "label": row["concentrated_shannon-entropy_interpretation"],
    }


@pytest.mark.parametrize("distribution", ["normal", "uniform"])
def test_entropy_follows_the_observed_counts(data: Path, tmp_path: Path, distribution: str) -> None:
    """Concentrated data scores below 1 (``low_diversity``), spread data above 1.5, both at most ln(bins + 2)."""
    entropy = _entropy(data, tmp_path / "metrics.parquet", distribution)

    assert entropy["concentrated"] < 1.0
    assert entropy["label"] == "low_diversity"
    assert 1.5 < entropy["spread"] <= np.log(BINS + 2)
