"""What ``distance.kernel_params`` ``degree`` and ``coefficient0`` do for ``mmd_poly``.

The kernel is (gamma · <a, b> + coefficient0) ^ degree. With ``degree: 1``
the constant cancels out of the MMD and ``mmd_poly`` equals ``mmd_linear``;
with ``degree: 2`` the constant weighs the means against the second moments.
"""

from pathlib import Path
from typing import Any

from dqm_ml_job.cli import run
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tests.utils.seeds import get_test_seed

ROWS = 200


@pytest.fixture
def data(tmp_path: Path) -> Path:
    """Two parts of a 4-wide embedding, the second one shifted by 0.5."""
    rng = np.random.default_rng(get_test_seed())
    values = np.concatenate([rng.normal(0, 1, (ROWS // 2, 4)), rng.normal(0.5, 1, (ROWS // 2, 4))])
    emb = pa.FixedSizeListArray.from_arrays(pa.array(values.ravel().astype(np.float32)), 4)
    path = tmp_path / "data.parquet"
    pq.write_table(pa.table({"id": range(ROWS), "part": ["p"] * (ROWS // 2) + ["q"] * (ROWS // 2), "emb": emb}), path)
    return path


def _gap(data: Path, out: Path, metric: str, **kernel: float) -> float:
    distance: dict[str, Any] = {"metric": metric}
    if kernel:
        distance["kernel_params"] = kernel
    loader = {
        "name": "d",
        "type": "parquet",
        "path": str(data),
        "id_column": "id",
        "split": {"by": "part", "values": ["p", "q"]},
    }
    run(
        {
            "compute": {"progress_bar": False, "seed": 42},
            "dataloaders": {"loaders": [loader]},
            "gap": {
                "outputs": {"path": str(out)},
                "processors": [
                    {"name": "gap", "type": "domain_gap", "columns": {"input": ["emb"]}, "distance": distance}
                ],
            },
        }
    )
    return float(pq.read_table(out).to_pylist()[0][metric])


def test_degree_one_is_the_linear_mmd(data: Path, tmp_path: Path) -> None:
    """``degree: 1``: ``mmd_poly`` equals ``mmd_linear``, whatever ``coefficient0``."""
    linear = _gap(data, tmp_path / "linear.parquet", "mmd_linear")

    for c in (0.0, 5.0):
        poly = _gap(data, tmp_path / f"poly_{c}.parquet", "mmd_poly", degree=1.0, gamma=1.0, coefficient0=c)
        assert poly == pytest.approx(linear, rel=1e-4)


def test_coefficient0_changes_the_degree_two_score(data: Path, tmp_path: Path) -> None:
    """``degree: 2``: ``coefficient0`` 0 and 1 give different scores, and both differ from the default degree 3."""
    zero = _gap(data, tmp_path / "zero.parquet", "mmd_poly", degree=2.0, coefficient0=0.0)
    one = _gap(data, tmp_path / "one.parquet", "mmd_poly", degree=2.0, coefficient0=1.0)
    default = _gap(data, tmp_path / "default.parquet", "mmd_poly")

    assert zero != pytest.approx(one, rel=1e-3)
    assert default not in (pytest.approx(zero, rel=1e-3), pytest.approx(one, rel=1e-3))
