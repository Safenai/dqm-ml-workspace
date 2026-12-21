"""What the ``representativeness`` ``interpretation`` and ``ks`` settings do in a job.

- ``interpretation`` relabels the verdicts; a label left unset keeps its
  identifier (``follows_distribution``, ``high_diversity``, …).
- ``ks.*`` sizes the samples collected per batch for ``kolmogorov-smirnov``;
  no sample is collected without it.
- ``metrics`` left out computes all four Metrics against ``normal`` /
  ``uniform``, and chi-square, GRTE and Shannon entropy against ``custom``.
- ``alpha`` is the p-value below which a test rejects; ``epsilon`` replaces
  a zero standard deviation (or range); ``expected_counts_method`` computes
  or draws the expected counts; ``grte.*`` scales and labels GRTE.
- ``distribution_params`` gives the target's parameters instead of
  estimating them; the removed ``mean_std_estimation`` stops the job at
  startup with what to write instead.
"""

import logging
from pathlib import Path
import re
from typing import Any

from dqm_ml_core.metrics.representativeness import RepresentativenessProcessor
from dqm_ml_job.cli import run
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tests.utils.seeds import get_test_seed

ROWS = 2000
IDENTIFIERS = {
    "follows_distribution",
    "does_not_follow_distribution",
    "high_diversity",
    "low_diversity",
    "high_representativeness",
    "low_representativeness",
}
CUSTOM = {
    "follows_distribution": "fits",
    "does_not_follow_distribution": "diverges",
    "high_diversity": "varied",
    "low_diversity": "flat",
    "high_representativeness": "representative",
    "low_representativeness": "under-represented",
}


@pytest.fixture
def data(tmp_path: Path) -> Path:
    """``normal`` follows a normal distribution; ``skewed`` (exponential) does not."""
    rng = np.random.default_rng(get_test_seed())
    path = tmp_path / "data.parquet"
    table = {"id": list(range(ROWS)), "normal": rng.normal(0, 1, ROWS), "skewed": rng.exponential(1.0, ROWS)}
    pq.write_table(pa.table(table), path)
    return path


def _job(data: Path, out: Path, **settings: Any) -> dict[str, Any]:
    processor = {"name": "repr", "type": "representativeness", "columns": {"input": ["normal", "skewed"]}, **settings}
    return {
        "compute": {"progress_bar": False, "seed": 42},
        "dataloaders": {
            "loaders": [{"name": "d", "type": "parquet", "path": str(data), "batch_size": ROWS, "id_column": "id"}]
        },
        "metrics": {"outputs": {"path": str(out)}, "processors": [processor]},
    }


def _labels(out: Path) -> dict[str, str]:
    row = pq.read_table(out).to_pylist()[0]
    return {k: v for k, v in row.items() if k.endswith("_interpretation")}


@pytest.mark.parametrize(
    ("interpretation", "allowed"),
    [
        (None, IDENTIFIERS),
        ({"follows_distribution": "fits"}, (IDENTIFIERS - {"follows_distribution"}) | {"fits"}),
        (CUSTOM, set(CUSTOM.values())),
    ],
    ids=["no_block", "one_label", "six_labels"],
)
def test_unset_labels_keep_their_identifier(
    data: Path, tmp_path: Path, interpretation: dict[str, str] | None, allowed: set[str]
) -> None:
    """Every verdict is a configured label or, for a label left unset, its identifier."""
    out = tmp_path / "metrics.parquet"
    settings = {} if interpretation is None else {"interpretation": interpretation}

    run(_job(data, out, **settings))

    labels = _labels(out)
    assert set(labels.values()) <= allowed, labels
    assert labels["normal_chi-square_interpretation"] != labels["skewed_chi-square_interpretation"]


def _sample_sizes(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record the size of each sample the processor collects."""
    sizes: list[int] = []
    collect = RepresentativenessProcessor._compute_batch_ks_sample

    def spy(self: RepresentativenessProcessor, values: Any) -> np.ndarray | None:
        sample = collect(self, values)
        if sample is not None:
            sizes.append(len(sample))
        return sample

    monkeypatch.setattr(RepresentativenessProcessor, "_compute_batch_ks_sample", spy)
    return sizes


def test_ks_sample_size_sizes_the_ks_samples(data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``ks.sample_size: 30`` caps the KS samples at 30; with ``metrics: [chi-square]`` none is collected."""
    sizes = _sample_sizes(monkeypatch)
    run(_job(data, tmp_path / "default.parquet", metrics=["kolmogorov-smirnov"]))
    default = list(sizes)
    sizes.clear()
    run(_job(data, tmp_path / "capped.parquet", metrics=["kolmogorov-smirnov"], ks={"sample_size": 30}))
    capped = list(sizes)
    sizes.clear()

    run(_job(data, tmp_path / "chi.parquet", metrics=["chi-square"]))

    assert default == [ROWS // 20, ROWS // 20]
    assert capped == [30, 30]
    assert sizes == []


def test_distribution_params_replace_the_estimate(data: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Given ``distribution_params`` are the target: N(0, 1) rows against N(5, 3) are rejected, without a warning."""
    plain = tmp_path / "plain.parquet"
    run(_job(data, plain, metrics=["chi-square"]))
    params = [{"column": "normal", "mean": 5.0, "std": 3.0}, {"column": "skewed", "mean": 1.0, "std": 1.0}]
    with_params = tmp_path / "with_params.parquet"

    with caplog.at_level(logging.WARNING):
        run(_job(data, with_params, metrics=["chi-square"], distribution_params=params))

    assert _row(with_params)["normal_chi-square_p_value"] == 0.0
    assert _row(plain)["normal_chi-square_p_value"] > 0.0
    assert not [r for r in caplog.records if "distribution_params" in r.getMessage()]


@pytest.mark.parametrize(
    ("mode", "what_to_write"),
    [
        ("user_provided", "keep distribution_params and remove the key"),
        ("from_all_data", "remove the key (estimating from all the data is the default)"),
        ("from_first_batch", "this mode was removed: the first batch's sampling error"),
        ("per_batch", "this mode was removed: each batch fitted on its own parameters missed a drift"),
    ],
)
def test_mean_std_estimation_stops_at_startup(data: Path, tmp_path: Path, mode: str, what_to_write: str) -> None:
    """``mean_std_estimation`` was removed: the job stops before reading data and says what to write instead."""
    out = tmp_path / "metrics.parquet"
    message = f"[repr] 'mean_std_estimation' was removed (got '{mode}'): "
    with pytest.raises(ValueError, match=re.escape(message)) as err:
        run(_job(data, out, mean_std_estimation=mode))
    assert what_to_write in str(err.value)
    assert not out.exists()


def test_distribution_params_row_on_a_column_not_analyzed(data: Path, tmp_path: Path) -> None:
    """A ``distribution_params`` row on a column that is not an input: error naming it."""
    params = [
        {"column": "normal", "mean": 0.0, "std": 1.0},
        {"column": "skewed", "mean": 1.0, "std": 1.0},
        {"column": "other", "mean": 0.0, "std": 1.0},
    ]

    job = _job(data, tmp_path / "metrics.parquet", distribution_params=params)
    with pytest.raises(ValueError, match=r"\[repr\] .*'other'"):
        run(job)


def _counts(monkeypatch: pytest.MonkeyPatch) -> list[tuple[np.ndarray, np.ndarray]]:
    """Record the observed and expected counts each GRTE computation compares."""
    seen: list[tuple[np.ndarray, np.ndarray]] = []
    grte = RepresentativenessProcessor._compute_grte_metric

    def spy(self: RepresentativenessProcessor, obs: np.ndarray, exp: np.ndarray) -> dict[str, Any]:
        seen.append((obs.copy(), exp.copy()))
        return grte(self, obs, exp)

    monkeypatch.setattr(RepresentativenessProcessor, "_compute_grte_metric", spy)
    return seen


def test_uniform_counts_values_outside_the_first_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Uniform bins fixed on a first batch in [0, 1]: a second batch in (1, 2] is counted in the outer bin.

    The target spans the min and max of all the rows: the outer bin above
    the first batch expects its share of them.
    """
    rng = np.random.default_rng(get_test_seed())
    path = tmp_path / "uniform.parquet"
    values = np.concatenate([rng.uniform(0.0, 1.0, 100), rng.uniform(1.0 + 1e-6, 2.0, 100)])
    pq.write_table(pa.table({"id": list(range(200)), "u": values}), path)
    config = _job(path, tmp_path / "metrics.parquet", distribution="uniform", metrics=["grte"])
    config["dataloaders"]["loaders"][0]["batch_size"] = 100
    config["metrics"]["processors"][0]["columns"] = {"input": ["u"]}
    seen = _counts(monkeypatch)

    run(config)

    obs, exp = seen[0]
    assert obs.sum() == 200
    assert exp.sum() == pytest.approx(200)
    assert obs[0] == 0
    assert obs[-1] == 100
    assert exp[0] == 0
    first_max, low, high = values[:100].max(), values.min(), values.max()
    assert exp[-1] == pytest.approx(200 * (high - first_max) / (high - low), rel=1e-9)


def test_uniform_given_range_counts_values_outside_in_the_outer_bins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Uniform on a given [0, 1]: the bins span it whatever the first batch; values above it fill the outer bin.

    The target expects nothing outside the given range: the outer bins'
    expected counts are 0.
    """
    rng = np.random.default_rng(get_test_seed())
    path = tmp_path / "uniform.parquet"
    values = np.concatenate([rng.uniform(0.0, 1.0, 100), rng.uniform(1.0 + 1e-6, 2.0, 20)])
    pq.write_table(pa.table({"id": list(range(120)), "u": values}), path)
    params = [{"column": "u", "min": 0.0, "max": 1.0}]
    config = _job(
        path, tmp_path / "metrics.parquet", distribution="uniform", metrics=["grte"], distribution_params=params
    )
    config["dataloaders"]["loaders"][0]["batch_size"] = 100
    config["metrics"]["processors"][0]["columns"] = {"input": ["u"]}
    seen = _counts(monkeypatch)

    run(config)

    obs, exp = seen[0]
    assert (obs[0], obs[-1], obs[1:-1].sum()) == (0, 20, 100)
    assert (exp[0], exp[-1]) == (0, 0)
    assert exp[1:-1] == pytest.approx(np.full(10, 12.0))


def _row(out: Path) -> dict[str, Any]:
    row: dict[str, Any] = pq.read_table(out).to_pylist()[0]
    return row


def test_alpha_sets_the_verdict(data: Path, tmp_path: Path) -> None:
    """The verdict is ``follows`` when the p-value reaches ``alpha``: half the p-value follows, above it does not."""
    run(_job(data, tmp_path / "default.parquet", metrics=["chi-square"]))
    p_value = _row(tmp_path / "default.parquet")["normal_chi-square_p_value"]

    verdicts = []
    for alpha in (p_value / 2, (p_value + 1) / 2):
        out = tmp_path / f"alpha_{alpha}.parquet"
        run(_job(data, out, metrics=["chi-square"], alpha=alpha))
        verdicts.append(_row(out)["normal_chi-square_interpretation"])

    assert verdicts == ["follows_distribution", "does_not_follow_distribution"]


def test_epsilon_replaces_a_zero_std(data: Path, tmp_path: Path) -> None:
    """A given ``std: 0`` is replaced by ``epsilon``: N(0, 1) data follows with ``epsilon: 1`` only.

    ``alpha`` is set far below the default so the verdict on ``epsilon: 1`` does not depend on
    the draw (with ``alpha: 0.05`` one seed in twenty rejects a true N(0, 1) by chance), while
    ``epsilon: 1e-9`` still gives a p-value of zero.
    """
    params = [{"column": "normal", "mean": 0.0, "std": 0.0}]
    verdicts = []
    for epsilon in (1e-9, 1.0):
        out = tmp_path / f"epsilon_{epsilon}.parquet"
        settings = {
            "distribution_params": params,
            "epsilon": epsilon,
            "alpha": 1e-6,
        }
        processor = {"columns": {"input": ["normal"]}, "metrics": ["chi-square"], **settings}
        config = _job(data, out)
        config["metrics"]["processors"][0].update(processor)
        run(config)
        verdicts.append(_row(out)["normal_chi-square_interpretation"])

    assert verdicts == ["does_not_follow_distribution", "follows_distribution"]


def test_expected_counts_method(data: Path, tmp_path: Path) -> None:
    """``cdf`` computes the expected counts, ``monte_carlo`` draws them: the chi-square statistics differ."""
    statistics = {}
    for method in ("cdf", "monte_carlo"):
        out = tmp_path / f"{method}.parquet"
        run(_job(data, out, metrics=["chi-square"], expected_counts_method=method))
        statistics[method] = _row(out)["normal_chi-square_statistic"]

    assert statistics["cdf"] != pytest.approx(statistics["monte_carlo"], rel=1e-6)


def test_grte_scaling_factor_and_threshold(data: Path, tmp_path: Path) -> None:
    """GRTE = exp(scaling_factor * |H_exp - H_obs|).

    Doubling the factor squares the value; ``threshold`` sets the label.
    """
    values = {}
    for factor in (-2.0, -4.0):
        out = tmp_path / f"factor_{factor}.parquet"
        run(_job(data, out, metrics=["grte"], grte={"scaling_factor": factor}))
        values[factor] = _row(out)["skewed_grte_grte_value"]
    assert values[-4.0] == pytest.approx(values[-2.0] ** 2)

    labels = []
    for threshold in (values[-2.0] / 2, (values[-2.0] + 1) / 2):
        out = tmp_path / f"threshold_{threshold}.parquet"
        run(_job(data, out, metrics=["grte"], grte={"threshold": threshold}))
        labels.append(_row(out)["skewed_grte_interpretation"])
    assert labels == ["high_representativeness", "low_representativeness"]


def test_ks_min_sample_size_raises_the_samples(data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """2 000 rows / ``sample_divisor`` 20 = 100 samples per batch; ``min_sample_size: 300`` raises it to 300."""
    sizes = _sample_sizes(monkeypatch)

    run(_job(data, tmp_path / "metrics.parquet", metrics=["kolmogorov-smirnov"], ks={"min_sample_size": 300}))

    assert sizes == [300, 300]


@pytest.mark.parametrize("distribution", ["normal", "uniform"])
def test_default_metrics_are_all_four(data: Path, tmp_path: Path, distribution: str) -> None:
    """Without ``metrics``, ``normal`` and ``uniform`` compute chi-square, GRTE, KS and Shannon entropy."""
    out = tmp_path / "metrics.parquet"
    run(_job(data, out, distribution=distribution))

    names = set(_row(out))
    for metric in ("chi-square_p_value", "grte_grte_value", "kolmogorov-smirnov_p_value", "shannon-entropy_entropy"):
        assert f"normal_{metric}" in names


def test_default_metrics_with_custom_leave_ks_out(data: Path, tmp_path: Path) -> None:
    """Without ``metrics``, ``custom`` computes chi-square, GRTE and Shannon entropy, and no KS column."""
    edges = np.linspace(-4.0, 8.0, 13)
    reference = [
        {"column": c, "edges": edges.tolist(), "counts": [10, 20, 40, 80, 80, 40, 20, 10, 5, 3, 2, 1]}
        for c in ("normal", "skewed")
    ]
    out = tmp_path / "metrics.parquet"
    run(_job(data, out, distribution="custom", reference=reference))

    names = set(_row(out))
    for metric in ("chi-square_p_value", "grte_grte_value", "shannon-entropy_entropy"):
        assert f"normal_{metric}" in names
    assert not [n for n in names if "kolmogorov-smirnov" in n]
