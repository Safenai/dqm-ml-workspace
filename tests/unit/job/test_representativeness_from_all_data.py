"""``mean_std_estimation: from_all_data`` (the default): the target's parameters come from every row, in one pass.

The bins are cut on the first batch; each batch also reports its count,
mean and sum of squared deviations (``normal``) or its count, min and max
(``uniform``), merged when the job computes the metrics. The expected
counts and the KS curve use the merged parameters, so the result no longer
depends on the batch size.
"""

from pathlib import Path
from typing import Any

from dqm_ml_core.metrics.representativeness import RepresentativenessProcessor
from dqm_ml_job.cli import run
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scipy import stats
from tests.utils.seeds import get_test_seed

ROWS = 2000
BATCH_SIZES = (ROWS, 500, 100)
FOLLOWS = stats.chi2.ppf(0.95, 9)
"""Chi-square statistic below which 10 bins follow the target at alpha 0.05."""


def _write(path: Path, values: np.ndarray) -> Path:
    pq.write_table(pa.table({"id": list(range(len(values))), "x": values}), path)
    return path


def _job(data: Path, out: Path, batch_size: int, **settings: Any) -> dict[str, Any]:
    processor = {"name": "repr", "type": "representativeness", "columns": {"input": ["x"]}, **settings}
    return {
        "compute": {"progress_bar": False, "seed": 42},
        "dataloaders": {
            "loaders": [
                {"name": "d", "type": "parquet", "path": str(data), "batch_size": batch_size, "id_column": "id"}
            ]
        },
        "metrics": {"outputs": {"path": str(out)}, "processors": [processor]},
    }


def _run(data: Path, out: Path, batch_size: int, **settings: Any) -> dict[str, Any]:
    run(_job(data, out, batch_size, **settings))
    row: dict[str, Any] = pq.read_table(out).to_pylist()[0]
    return row


def _quantiles(distribution: Any) -> np.ndarray:
    """``ROWS`` values spread exactly as ``distribution`` (its quantiles at (i + 0.5) / ROWS)."""
    return np.asarray(distribution.ppf((np.arange(ROWS) + 0.5) / ROWS), dtype=np.float64)


@pytest.mark.parametrize("settings", [{}, {"mean_std_estimation": "from_all_data"}], ids=["default", "explicit"])
@pytest.mark.parametrize("order", ["shuffled", "sorted"])
def test_normal_follows_whatever_the_batch_size(tmp_path: Path, order: str, settings: dict[str, Any]) -> None:
    """Rows spread as N(5, 2): chi-square follows in one batch and in batches of 500 and 100, shuffled or sorted.

    ``from_first_batch`` takes the first 100 sorted rows, the lowest 5 %, as
    the whole dataset's target and rejects it outright.
    """
    values = _quantiles(stats.norm(5.0, 2.0))
    if order == "shuffled":
        values = np.random.default_rng(get_test_seed()).permutation(values)
    data = _write(tmp_path / "normal.parquet", values)

    for batch_size in BATCH_SIZES:
        result = _run(data, tmp_path / f"{batch_size}.parquet", batch_size, metrics=["chi-square"], **settings)
        assert result["x_chi-square_statistic"] < FOLLOWS, batch_size
        assert result["x_chi-square_interpretation"] == "follows_distribution"

    if order == "sorted":
        first_out = tmp_path / "first.parquet"
        first = _run(data, first_out, 100, metrics=["chi-square"], mean_std_estimation="from_first_batch")
        assert first["x_chi-square_p_value"] < 1e-6


@pytest.mark.parametrize("order", ["shuffled", "sorted"])
def test_uniform_follows_whatever_the_batch_size(tmp_path: Path, order: str) -> None:
    """Rows spread as U(3, 13): chi-square follows with the min and max of all the rows, in every batching."""
    values = _quantiles(stats.uniform(3.0, 10.0))
    if order == "shuffled":
        values = np.random.default_rng(get_test_seed()).permutation(values)
    data = _write(tmp_path / "uniform.parquet", values)

    for batch_size in BATCH_SIZES:
        out = tmp_path / f"{batch_size}.parquet"
        result = _run(data, out, batch_size, distribution="uniform", metrics=["chi-square"])
        assert result["x_chi-square_statistic"] < FOLLOWS, batch_size
        assert result["x_chi-square_interpretation"] == "follows_distribution"


def test_ks_reference_uses_all_the_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """KS compares the samples with N(mean, std) of all the rows, not of the first batch nor of the samples."""
    rng = np.random.default_rng(get_test_seed())
    values = np.concatenate([rng.normal(0, 1, 300), rng.normal(3, 2, 100)])
    data = _write(tmp_path / "two_batches.parquet", values)
    samples: list[np.ndarray] = []
    collect = RepresentativenessProcessor._compute_batch_ks_sample

    def spy(self: RepresentativenessProcessor, column: Any) -> np.ndarray | None:
        sample = collect(self, column)
        if sample is not None:
            samples.append(sample)
        return sample

    monkeypatch.setattr(RepresentativenessProcessor, "_compute_batch_ks_sample", spy)

    result = _run(data, tmp_path / "metrics.parquet", 300, metrics=["kolmogorov-smirnov"])

    expected = stats.kstest(np.concatenate(samples), stats.norm(values.mean(), values.std()).cdf).statistic
    assert result["x_kolmogorov-smirnov_statistic"] == pytest.approx(expected, rel=1e-9)
