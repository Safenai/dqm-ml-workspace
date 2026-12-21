"""Unit tests for representativeness against reference histograms (custom mode).

The processor is built from a configuration with ``reference:``. Covers
column coverage on the first batch (wildcard inputs), the adopted reference
edges, expected counts, the two-sample chi-square, self-consistency and
shift, out-of-range clipping, mass in empty reference bins, KS rejected
against a reference, and ``reset()`` keeping the reference.
"""

import json
import logging
from typing import Any

from dqm_ml_core.metrics.representativeness import RepresentativenessProcessor
from dqm_ml_core.utils.histogram import HistogramRecord
import numpy as np
import pyarrow as pa
import pytest
from scipy import stats
from tests.utils.seeds import get_test_seed

_EDGES = np.linspace(0.0, 10.0, 11)


def _reference_record(column: str, values: np.ndarray) -> HistogramRecord:
    """Build a reference record from raw values on ``_EDGES`` (clipped like the producer)."""
    clipped = np.clip(values, _EDGES[0], _EDGES[-1])
    return HistogramRecord(column=column, edges=_EDGES, counts=np.histogram(clipped, bins=_EDGES)[0])


def _records(n: int = 5000) -> dict[str, HistogramRecord]:
    """Build reference histograms for columns ``x`` (normal) and ``y`` (uniform)."""
    rng = np.random.default_rng(get_test_seed())
    x = rng.normal(5.0, 1.5, n).clip(0.0, 10.0)
    y = rng.uniform(0.0, 10.0, n)
    return {"x": _reference_record("x", x), "y": _reference_record("y", y)}


def _as_config(records: list[HistogramRecord]) -> list[dict[str, Any]]:
    """Write histogram records as the ``reference:`` entries of a configuration."""
    return [{"column": r.column, "edges": r.edges.tolist(), "counts": r.counts.tolist()} for r in records]


def _proc(
    columns: list[str] | None = None, reference: list[HistogramRecord] | None = None, **overrides: Any
) -> RepresentativenessProcessor:
    """Build a custom-mode processor; by default the reference holds the literal input columns of ``_records``."""
    inputs = columns or ["x", "y"]
    if reference is None:
        records = _records()
        reference = [records[c] for c in inputs if c in records] or list(records.values())
    config: dict[str, Any] = {
        "columns": {"input": inputs},
        "distribution": "custom",
        "reference": _as_config(reference),
    }
    config.update(overrides)
    return RepresentativenessProcessor(name="repr", config=config)


def _run(proc: RepresentativenessProcessor, batches: list[dict[str, np.ndarray]]) -> dict[str, Any]:
    """Run batches through the processor as the job does and return compute()."""
    accumulator: dict[str, list[pa.Array]] = {}
    for data in batches:
        batch = pa.RecordBatch.from_pydict({k: pa.array(v) for k, v in data.items()})
        features = proc.select_columns(batch, prev_features={})
        for key, value in proc.compute_batch_metric(features).items():
            accumulator.setdefault(key, []).append(value)
    merged = {key: pa.concat_arrays(values) for key, values in accumulator.items()}
    return proc.compute(merged)


def _target(n: int = 3000, shift: float = 0.0, seed_offset: int = 1) -> dict[str, np.ndarray]:
    """Draw a target from the reference's distributions (optionally shifted)."""
    rng = np.random.default_rng(get_test_seed() + seed_offset)
    return {
        "x": (rng.normal(5.0, 1.5, n) + shift).clip(0.0, 10.0),
        "y": rng.uniform(0.0, 10.0, n),
    }


def _metadata(result: dict[str, Any]) -> dict[str, Any]:
    """Decode the JSON metadata of a compute() result."""
    return json.loads(result["_metadata"])


class TestCustomReference:
    """Checks of the reference columns on the first batch, and of KS against a reference."""

    def test_wildcard_column_missing_at_first_batch(self) -> None:
        """Wildcard columns resolve at the first batch; a resolved column without a reference fails there."""
        proc = _proc(["*"])
        batch = pa.RecordBatch.from_pydict({"x": [1.0], "y": [1.0], "z": [2.0]})
        with pytest.raises(ValueError, match=r"\['z'\] not found in the reference"):
            proc.select_columns(batch, prev_features={})

    def test_wildcard_reference_column_not_resolved(self) -> None:
        """A reference column that no wildcard resolves to fails on the first batch, naming it."""
        proc = _proc(["*"])
        batch = pa.RecordBatch.from_pydict({"x": [1.0]})
        with pytest.raises(ValueError, match=r"\[repr\] the reference has entries for column\(s\) \['y'\]"):
            proc.select_columns(batch, prev_features={})

    def test_wildcard_resolves_matching_columns(self) -> None:
        """A wildcard matching only reference columns resolves and computes."""
        proc = _proc(["[xy]"])
        result = _run(proc, [_target()])
        assert "x_chi-square_p_value" in result
        assert "y_chi-square_p_value" in result

    def test_default_metrics_without_ks(self) -> None:
        """Without ``metrics``, custom computes chi-square, GRTE and Shannon entropy."""
        result = _run(_proc(), [_target()])
        assert {"x_chi-square_p_value", "x_grte_grte_value", "x_shannon-entropy_entropy"} <= set(result)
        assert not [k for k in result if "kolmogorov-smirnov" in k]

    def test_ks_rejected(self) -> None:
        """A processor built without the job cannot take a reference with KS, explicit or default."""
        explicit = RepresentativenessProcessor(
            name="repr", config={"columns": {"input": ["x", "y"]}, "metrics": ["chi-square", "kolmogorov-smirnov"]}
        )
        default = RepresentativenessProcessor(name="repr", config={"columns": {"input": ["x", "y"]}})
        for proc in (explicit, default):
            records = _records()
            with pytest.raises(ValueError, match="needs the reference's values") as excinfo:
                proc._use_reference(records)
            assert "without it" in str(excinfo.value)

    def test_batch_without_reference_fails(self) -> None:
        """A custom-mode processor without its reference fails with a clear message."""
        proc = RepresentativenessProcessor(name="repr", config={"columns": {"input": ["x"]}, "metrics": ["chi-square"]})
        proc.distribution = "custom"
        batch = {"x": pa.array([1.0])}
        with pytest.raises(ValueError, match="needs its reference histograms"):
            proc.compute_batch_metric(batch)


class TestCustomCompute:
    """Computation against the reference."""

    def test_shannon_entropy_of_the_observed_counts(self) -> None:
        """``shannon-entropy`` is the entropy of the target's counts on the reference bins, not of the reference."""
        proc = _proc(["x"], metrics=["shannon-entropy"])
        values = np.full(3000, 2.5)
        values[:300] = 7.5

        result = _run(proc, [{"x": values}])

        expected = stats.entropy(np.histogram(values, bins=_EDGES)[0])
        assert result["x_shannon-entropy_entropy"] == pytest.approx(expected)
        assert result["x_shannon-entropy_entropy"] < 0.5

    def test_uses_reference_edges(self) -> None:
        """The observed histogram is counted on the reference edges exactly."""
        proc = _proc(["x"], metrics=["chi-square"])
        values = _target()["x"]
        batch_metrics = proc.compute_batch_metric({"x": pa.array(values)})
        counts = batch_metrics["x_hist"].flatten().to_numpy()
        np.testing.assert_array_equal(counts, np.histogram(values, bins=_EDGES)[0])

    def test_expected_counts_from_reference(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """GRTE's expected counts = counts_ref * total_obs / total_ref."""
        reference = _records()
        proc = _proc(["x"], metrics=["grte"])
        seen: dict[str, np.ndarray] = {}
        original = proc._compute_grte_metric

        def spy(obs: np.ndarray, exp: np.ndarray) -> dict[str, Any]:
            seen["obs"], seen["exp"] = obs, exp
            return original(obs, exp)

        monkeypatch.setattr(proc, "_compute_grte_metric", spy)
        target = _target(n=1234)
        _run(proc, [target])
        ref_counts = reference["x"].counts
        np.testing.assert_allclose(seen["exp"], ref_counts * 1234 / ref_counts.sum())
        assert seen["obs"].sum() == 1234

    def test_two_sample_chi_square_closed_form(self) -> None:
        """Chi-square is the 2 x k homogeneity test of the reference and observed counts (k - 1 dof)."""
        record = HistogramRecord(column="y", edges=_EDGES, counts=np.array([10, 20, 30, 40, 0, 0, 0, 0, 0, 0]))
        values = np.repeat([0.5, 1.5, 2.5, 3.5], [8, 6, 4, 2])
        result = _run(_proc(["y"], reference=[record], metrics=["chi-square"]), [{"y": values[:7]}, {"y": values[7:]}])
        r, o = np.array([10.0, 20.0, 30.0, 40.0]), np.array([8.0, 6.0, 4.0, 2.0])
        k1, k2 = np.sqrt(o.sum() / r.sum()), np.sqrt(r.sum() / o.sum())
        statistic = float(np.sum((k1 * r - k2 * o) ** 2 / (r + o)))
        assert result["y_chi-square_statistic"] == pytest.approx(statistic)
        assert result["y_chi-square_p_value"] == pytest.approx(stats.chi2.sf(statistic, df=3))

    def test_observed_in_empty_reference_bin_raises_statistic(self) -> None:
        """A compared value in a bin empty in the reference counts in chi-square."""
        record = HistogramRecord(column="y", edges=_EDGES, counts=np.array([10, 10, 10, 10, 0, 0, 0, 0, 0, 0]))
        base = np.repeat([0.5, 1.5, 2.5, 3.5], 5)
        without = _run(_proc(["y"], reference=[record], metrics=["chi-square"]), [{"y": base}])
        with_empty = _run(
            _proc(["y"], reference=[record], metrics=["chi-square"]), [{"y": np.append(base, [5.5, 5.5])}]
        )
        assert without["y_chi-square_statistic"] == pytest.approx(0.0, abs=1e-12)
        assert with_empty["y_chi-square_statistic"] > 1.0
        assert with_empty["y_chi-square_p_value"] < without["y_chi-square_p_value"]

    def test_fewer_than_two_bins_insufficient(self) -> None:
        """Reference and compared values all in one bin → ``insufficient_bins``."""
        record = HistogramRecord(column="y", edges=_EDGES, counts=np.array([10, 0, 0, 0, 0, 0, 0, 0, 0, 0]))
        result = _run(_proc(["y"], reference=[record], metrics=["chi-square"]), [{"y": np.array([0.5, 0.6])}])
        assert result["y_chi-square_interpretation"] == "insufficient_bins"
        assert np.isnan(result["y_chi-square_p_value"])

    def test_self_consistency(self) -> None:
        """The reference's own data → chi-square statistic 0 and p-value 1."""
        rng = np.random.default_rng(get_test_seed())
        data = {"x": rng.normal(5.0, 1.5, 5000).clip(0.0, 10.0), "y": rng.uniform(0.0, 10.0, 5000)}
        proc = _proc(metrics=["chi-square", "grte"])
        result = _run(proc, [{k: v[:2000] for k, v in data.items()}, {k: v[2000:] for k, v in data.items()}])
        for col in ("x", "y"):
            assert result[f"{col}_chi-square_statistic"] == pytest.approx(0.0, abs=1e-9)
            assert result[f"{col}_chi-square_p_value"] == pytest.approx(1.0)
            assert result[f"{col}_grte_grte_value"] == pytest.approx(1.0)

    def test_shifted_target_diverges(self) -> None:
        """A shifted target → p < alpha and the 'does not follow' label."""
        proc = _proc(["x"], metrics=["chi-square"])
        result = _run(proc, [_target(shift=1.5)])
        assert result["x_chi-square_p_value"] < 0.05
        assert result["x_chi-square_interpretation"] == "does_not_follow_distribution"

    def test_same_distribution_follows(self) -> None:
        """An independent draw from the reference's distribution follows it."""
        proc = _proc(["y"], metrics=["chi-square"])
        result = _run(proc, [_target()])
        assert result["y_chi-square_p_value"] >= 0.05

    def test_out_of_range_clipped_warned_once(self, caplog: pytest.LogCaptureFixture) -> None:
        """Out-of-range values clip into edge bins, one warning, counts in metadata."""
        proc = _proc(["y"], metrics=["chi-square"])
        batches = [{"y": np.array([-5.0, 1.0, 2.0])}, {"y": np.array([3.0, 12.0, 15.0, np.inf])}]
        with caplog.at_level(logging.WARNING):
            result = _run(proc, batches)
        warnings = [r for r in caplog.records if "outside the reference range" in r.getMessage()]
        assert len(warnings) == 1
        columns = _metadata(result)["columns"]["y"]
        assert (columns["underflow"], columns["overflow"]) == (1, 3)

    def test_mass_in_empty_reference_bins(self, caplog: pytest.LogCaptureFixture) -> None:
        """Observed values in zero-count reference bins → warning + metadata count."""
        record = HistogramRecord(
            column="y",
            edges=_EDGES,
            counts=np.array([10, 10, 10, 10, 10, 10, 10, 10, 20, 0]),
        )
        proc = _proc(["y"], reference=[record], metrics=["chi-square"])
        with caplog.at_level(logging.WARNING):
            result = _run(proc, [{"y": np.array([0.5, 1.5, 2.5, 9.5, 9.6])}])
        assert "bins where the reference has no value" in caplog.text
        assert _metadata(result)["columns"]["y"]["observed_in_empty_reference_bins"] == 2

    def test_metadata(self) -> None:
        """``_metadata`` says the reference comes from the configuration, with its sample counts."""
        proc = _proc(metrics=["chi-square"])
        meta = _metadata(_run(proc, [_target()]))
        assert meta["distribution"] == "custom"
        assert meta["bins"] == 10
        assert meta["reference"] == {"source": "configuration", "sample_count": {"x": 5000, "y": 5000}}
        assert meta["columns_analyzed"] == ["x", "y"]

    def test_reset_keeps_reference(self) -> None:
        """``reset()`` between selections keeps the reference and its edges."""
        proc = _proc(metrics=["chi-square"])
        first = _run(proc, [_target()])
        proc.reset()
        np.testing.assert_array_equal(proc._bin_edges["x"], _EDGES)
        second = _run(proc, [_target()])
        assert first["x_chi-square_p_value"] == pytest.approx(second["x_chi-square_p_value"])

    def test_reset_re_resolves_wildcards(self) -> None:
        """Wildcard columns are resolved again for the next selection: a new column there is checked."""
        proc = _proc(["*"], metrics=["chi-square"])
        assert "x_chi-square_p_value" in _run(proc, [_target()])
        proc.reset()
        batches = [{**_target(), "z": np.ones(3000)}]
        with pytest.raises(ValueError, match=r"\['z'\] not found in the reference"):
            _run(proc, batches)
