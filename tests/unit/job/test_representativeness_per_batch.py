"""``mean_std_estimation: per_batch``: each batch is compared with the distribution around its own parameters.

The bins are fixed on the first batch (with outer bins, so no value is
lost); each batch adds its observed counts and its expected counts, built
from its own mean/std (``normal``) or min/max (``uniform``). Chi-square and
GRTE compare the sums; KS compares the samples with the mixture of the
per-batch curves, each weighted by its row count. A drift of the mean
across batches is not detected, by design.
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


def _write(path: Path, batches: list[np.ndarray]) -> Path:
    values = np.concatenate(batches)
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


def _result(out: Path) -> dict[str, Any]:
    row: dict[str, Any] = pq.read_table(out).to_pylist()[0]
    return row


@pytest.fixture
def two_means(tmp_path: Path) -> Path:
    """1 000 rows from N(0, 1), then 1 000 rows from N(10, 1)."""
    rng = np.random.default_rng(get_test_seed())
    return _write(tmp_path / "two_means.parquet", [rng.normal(0, 1, 1000), rng.normal(10, 1, 1000)])


def test_per_batch_follows_each_batch(two_means: Path, tmp_path: Path) -> None:
    """Batches from N(0, 1) and N(10, 1): ``per_batch`` follows, ``from_first_batch`` does not.

    The ``per_batch`` statistic stays within sampling noise (below the 99.99 %
    quantile of chi-square with 9 degrees of freedom, so the test does not
    depend on the seed); ``from_first_batch`` rejects outright.
    """
    results = {}
    for mode in ("per_batch", "from_first_batch"):
        out = tmp_path / f"{mode}.parquet"
        run(_job(two_means, out, 1000, metrics=["chi-square"], mean_std_estimation=mode))
        results[mode] = _result(out)

    assert results["per_batch"]["x_chi-square_statistic"] < stats.chi2.ppf(0.9999, 9)
    assert results["from_first_batch"]["x_chi-square_p_value"] < 1e-6
    assert results["from_first_batch"]["x_chi-square_interpretation"] == "does_not_follow_distribution"


def test_grte_alone_uses_the_data(tmp_path: Path) -> None:
    """``metrics: [grte]`` with ``per_batch`` on N(10, 2): the expected counts come from the data, not N(0, 1)."""
    rng = np.random.default_rng(get_test_seed())
    data = _write(tmp_path / "shifted.parquet", [rng.normal(10, 2, 1000), rng.normal(10, 2, 1000)])
    out = tmp_path / "metrics.parquet"

    run(_job(data, out, 1000, metrics=["grte"], mean_std_estimation="per_batch"))

    assert _result(out)["x_grte_grte_value"] > 0.9


def test_ks_reference_is_the_weighted_mixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """KS compares the samples with sum_b n_b / n * N(mean_b, std_b), on batches of 300 and 100 rows."""
    rng = np.random.default_rng(get_test_seed())
    batches = [rng.normal(0, 1, 300), rng.normal(3, 2, 100)]
    data = _write(tmp_path / "mixture.parquet", batches)
    samples: list[np.ndarray] = []
    collect = RepresentativenessProcessor._compute_batch_ks_sample

    def spy(self: RepresentativenessProcessor, values: Any) -> np.ndarray | None:
        sample = collect(self, values)
        if sample is not None:
            samples.append(sample)
        return sample

    monkeypatch.setattr(RepresentativenessProcessor, "_compute_batch_ks_sample", spy)
    out = tmp_path / "metrics.parquet"

    run(_job(data, out, 300, metrics=["kolmogorov-smirnov"], mean_std_estimation="per_batch"))

    weights = [len(b) / 400 for b in batches]

    def mixture(x: np.ndarray) -> np.ndarray:
        return sum(w * stats.norm.cdf(x, b.mean(), b.std()) for w, b in zip(weights, batches, strict=True))

    expected = stats.kstest(np.concatenate(samples), mixture).statistic
    assert _result(out)["x_kolmogorov-smirnov_statistic"] == pytest.approx(expected, rel=1e-9)


def test_uniform_min_max_per_batch(tmp_path: Path) -> None:
    """Batches from U(0, 1) and U(5, 6): with ``per_batch`` each follows its own min/max."""
    rng = np.random.default_rng(get_test_seed())
    data = _write(tmp_path / "uniform.parquet", [rng.uniform(0, 1, 1000), rng.uniform(5, 6, 1000)])
    out = tmp_path / "metrics.parquet"

    run(_job(data, out, 1000, distribution="uniform", metrics=["chi-square"], mean_std_estimation="per_batch"))

    assert _result(out)["x_chi-square_statistic"] < stats.chi2.ppf(0.9999, 9)
