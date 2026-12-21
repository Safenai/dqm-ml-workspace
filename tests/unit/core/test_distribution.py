"""Unit tests for the ``distribution`` processor and its configuration.

Covers configuration validation (ranges and explicit edges), compute
outputs (counts, histogram metric keys and proportions), counting on uneven
edges, batch invariance, the out-of-range warning (once), and reset keeping
config-derived edges.
"""

import itertools
import logging
import re
from typing import Any

from dqm_ml_core import DistributionProcessor, HistogramRecord, PluginLoadedRegistry
from dqm_ml_core.models.config import JobConfig
from dqm_ml_core.models.processors import DistributionProcessorConfig
from dqm_ml_core.utils.histogram import histogram_from_metrics, histogram_keys
import numpy as np
import pyarrow as pa
from pydantic import ValidationError
import pytest
from tests.utils.seeds import get_test_seed

_RANGES = [{"column": "age", "min": 0.0, "max": 100.0}, {"column": "income", "min": 0.0, "max": 10.0}]
_AGE_EDGES = [0.0, 12.0, 60.0, 70.0]
"""Uneven age groups, as a user would declare them."""


def _config(**overrides: Any) -> dict[str, Any]:
    """Build a valid distribution processor config dict."""
    cfg: dict[str, Any] = {
        "type": "distribution",
        "columns": {"input": ["age", "income"]},
        "histogram": {"bins": 10, "ranges": _RANGES},
    }
    cfg.update(overrides)
    return cfg


def _run(proc: DistributionProcessor, batches: list[pa.RecordBatch]) -> dict[str, Any]:
    """Run batches through the processor as the job does and return compute()."""
    accumulator: dict[str, list[pa.Array]] = {}
    for batch in batches:
        features = proc.select_columns(batch, prev_features={})
        for key, value in proc.compute_batch_metric(features).items():
            accumulator.setdefault(key, []).append(value)
    merged = {key: pa.concat_arrays(values) for key, values in accumulator.items()}
    return proc.compute(merged)


def _data(n: int = 1000) -> dict[str, np.ndarray]:
    """Generate in-range test data for both columns."""
    rng = np.random.default_rng(get_test_seed())
    return {"age": rng.uniform(0, 100, n), "income": rng.normal(5, 1.5, n).clip(0, 10)}


def _records(result: dict[str, Any]) -> dict[str, HistogramRecord]:
    """Decode the histogram keys of a compute() result, indexed by column."""
    columns = [key[: -len("_count")] for key in result if key.endswith("_count")]
    return {col: histogram_from_metrics(col, result) for col in columns}


def _keys(col: str) -> list[str]:
    """Return the metric keys the processor writes for ``col``, in order."""
    return [f"{col}_count", *histogram_keys(col), f"{col}_hist_proportions"]


def _edges_config(age_edges: list[float] = _AGE_EDGES, bins: int | None = 10) -> dict[str, Any]:
    """Build a config where age gives explicit edges and income a range."""
    histogram: dict[str, Any] = {"ranges": [{"column": "age", "edges": age_edges}, _RANGES[1]]}
    if bins is not None:
        histogram["bins"] = bins
    return _config(histogram=histogram)


def _job_config(outputs: bool) -> dict[str, Any]:
    """Build a raw job config with one distribution processor, with or without metrics.outputs."""
    metrics: dict[str, Any] = {"processors": [{"name": "hist", "type": "distribution", **_config()}]}
    if outputs:
        metrics["outputs"] = {"path": "metrics.parquet"}
    return {"dataloaders": {"loaders": [{"name": "src", "type": "parquet", "path": "x"}]}, "metrics": metrics}


class TestDistributionConfig:
    """Configuration validation."""

    def test_valid_config(self) -> None:
        """Ranges equal to columns.input are accepted."""
        cfg = DistributionProcessorConfig.model_validate({"name": "d", **_config()})
        assert cfg.histogram.range_columns() == ["age", "income"]

    def test_missing_range_lists_both_sides(self) -> None:
        """An input column without a range is an error listing both sides."""
        values = {"name": "d", **_config(histogram={"bins": 5, "ranges": _RANGES[:1]})}
        with pytest.raises(ValidationError, match=r"without a range: \['income'\]"):
            DistributionProcessorConfig.model_validate(values)

    def test_extra_range_lists_both_sides(self) -> None:
        """A range for a column not in input is an error listing both sides."""
        values = {"name": "d", **_config(columns={"input": ["age"]})}
        with pytest.raises(ValidationError, match=r"not in input: \['income'\]"):
            DistributionProcessorConfig.model_validate(values)

    def test_duplicate_range(self) -> None:
        """A column declared twice is an error."""
        ranges = [*_RANGES, {"column": "age", "min": 1.0, "max": 2.0}]
        values = {"name": "d", **_config(histogram={"bins": 5, "ranges": ranges})}
        with pytest.raises(ValidationError, match=r"duplicate column\(s\) \['age'\]"):
            DistributionProcessorConfig.model_validate(values)

    @pytest.mark.parametrize(("low", "high"), [(5.0, 5.0), (6.0, 5.0)])
    def test_min_not_below_max(self, low: float, high: float) -> None:
        """A range with min >= max is an error naming the column."""
        ranges = [{"column": "age", "min": low, "max": high}, _RANGES[1]]
        values = {"name": "d", **_config(histogram={"bins": 5, "ranges": ranges})}
        with pytest.raises(ValidationError, match="column 'age' needs min < max"):
            DistributionProcessorConfig.model_validate(values)

    def test_non_finite_bound(self) -> None:
        """Infinite bounds are rejected."""
        ranges = [{"column": "age", "min": 0.0, "max": float("inf")}, _RANGES[1]]
        values = {"name": "d", **_config(histogram={"bins": 5, "ranges": ranges})}
        with pytest.raises(ValidationError, match="finite"):
            DistributionProcessorConfig.model_validate(values)

    def test_empty_ranges(self) -> None:
        """An empty ranges list is an error."""
        values = {"name": "d", **_config(histogram={"bins": 5, "ranges": []})}
        with pytest.raises(ValidationError, match="ranges"):
            DistributionProcessorConfig.model_validate(values)

    def test_edges_accepted_next_to_ranges(self) -> None:
        """A column may give explicit edges while another gives min and max."""
        cfg = DistributionProcessorConfig.model_validate({"name": "d", **_edges_config()})
        edges = cfg.histogram.column_edges()
        assert edges["age"] == _AGE_EDGES
        np.testing.assert_array_equal(edges["income"], np.linspace(0.0, 10.0, 11))

    def test_bins_not_needed_with_edges_only(self) -> None:
        """Without any min/max column, bins can be left out."""
        ranges = [{"column": "age", "edges": _AGE_EDGES}, {"column": "income", "edges": [0.0, 5.0, 10.0]}]
        cfg = DistributionProcessorConfig.model_validate({"name": "d", **_config(histogram={"ranges": ranges})})
        assert cfg.histogram.column_edges()["income"] == [0.0, 5.0, 10.0]

    def test_column_bins_override_the_default(self) -> None:
        """A range with its own ``bins`` is cut into that many bins; the others take ``histogram.bins``."""
        ranges = [{"column": "age", "min": 0.0, "max": 100.0, "bins": 4}, _RANGES[1]]
        values = {"name": "d", **_config(histogram={"bins": 10, "ranges": ranges})}
        cfg = DistributionProcessorConfig.model_validate(values)
        edges = cfg.histogram.column_edges()
        assert edges["age"] == [0.0, 25.0, 50.0, 75.0, 100.0]
        np.testing.assert_array_equal(edges["income"], np.linspace(0.0, 10.0, 11))

    def test_bins_refused_with_edges_only(self) -> None:
        """``histogram.bins`` is refused when every column gives edges: it would be read by none."""
        ranges = [{"column": "age", "edges": _AGE_EDGES}, {"column": "income", "edges": [0.0, 5.0, 10.0]}]
        values = {"name": "d", **_config(histogram={"bins": 10, "ranges": ranges})}
        with pytest.raises(ValidationError, match=r"every column gives 'edges' or its own 'bins' .*: remove it"):
            DistributionProcessorConfig.model_validate(values)

    def test_bins_required_with_a_range(self) -> None:
        """``histogram.bins`` is required as soon as one column gives min and max, and the message names it."""
        values = {"name": "d", **_edges_config(bins=None)}
        with pytest.raises(ValidationError, match=r"histogram.bins is required: column\(s\) \['income'\]"):
            DistributionProcessorConfig.model_validate(values)

    @pytest.mark.parametrize(
        ("entry", "message"),
        [
            ({"column": "age", "edges": [0.0, 10.0], "min": 0.0}, "gives both 'edges' and 'min'/'max'"),
            ({"column": "age"}, "needs 'min' and 'max', or 'edges'"),
            ({"column": "age", "min": 0.0}, "needs 'min' and 'max', or 'edges'"),
            ({"column": "age", "edges": [0.0]}, "needs at least 2 edges"),
            ({"column": "age", "edges": [0.0, 60.0, 12.0]}, "needs strictly increasing 'edges'"),
            ({"column": "age", "edges": [0.0, 12.0, 12.0]}, "needs strictly increasing 'edges'"),
            ({"column": "age", "edges": [0.0, float("inf")]}, "needs finite 'edges'"),
            ({"column": "age", "edges": [0.0, 10.0], "bins": 2}, "gives both 'edges' and 'bins'"),
        ],
    )
    def test_invalid_column_bins(self, entry: dict[str, Any], message: str) -> None:
        """A range entry with mixed, missing or invalid bins is an error naming the column."""
        values = {"name": "d", **_config(histogram={"bins": 5, "ranges": [entry, _RANGES[1]]})}
        with pytest.raises(ValidationError, match=f"column 'age' {re.escape(message)}"):
            DistributionProcessorConfig.model_validate(values)

    def test_removed_output_key_explained(self) -> None:
        """'output' is refused with a message pointing to metrics.outputs."""
        values = {"name": "d", **_config(output={"path": "r.parquet"})}
        with pytest.raises(ValidationError, match=r"'output' was removed.*metrics\.outputs"):
            DistributionProcessorConfig.model_validate(values)

    def test_removed_distributions_list_explained(self) -> None:
        """A root 'distributions:' list is refused with a message saying it was removed."""
        raw = {**_job_config(outputs=True), "distributions": [{"name": "ref", "path": "r.parquet"}]}
        with pytest.raises(ValidationError, match=r"'distributions:' list was removed"):
            JobConfig.model_validate(raw)

    def test_job_requires_metrics_outputs(self) -> None:
        """A distribution processor without metrics.outputs is a config error naming it."""
        job_config = _job_config(outputs=False)
        with pytest.raises(ValidationError, match=r"\['hist'\] write their histograms to metrics.outputs"):
            JobConfig.model_validate(job_config)
        JobConfig.model_validate(_job_config(outputs=True))

    def test_unknown_key_forbidden(self) -> None:
        """Unknown keys are rejected (extra='forbid')."""
        values = {"name": "d", **_config(range_source="first_batch")}
        with pytest.raises(ValidationError, match="range_source"):
            DistributionProcessorConfig.model_validate(values)

    def test_wildcard_checked_at_first_batch(self) -> None:
        """Wildcard inputs pass startup; mismatched resolved columns fail at the first batch."""
        proc = DistributionProcessor("d", _config(columns={"input": ["a*"]}))
        batch = pa.RecordBatch.from_pydict({"age": [1.0], "agility": [2.0], "income": [3.0]})
        with pytest.raises(ValueError, match=r"\[d\].*without a range: \['agility'\].*not in input: \['income'\]"):
            proc.select_columns(batch, prev_features={})

    def test_wildcard_resolves_to_ranges(self) -> None:
        """Wildcard inputs resolving to the range columns are accepted."""
        proc = DistributionProcessor("d", _config(columns={"input": ["*"], "exclude": ["id"]}))
        data = _data(50)
        batch = pa.RecordBatch.from_pydict({**data, "id": list(range(50))})
        result = _run(proc, [batch])
        assert sorted(_records(result)) == ["age", "income"]
        assert proc.generated_metrics() == [*_keys("age"), *_keys("income")]


def test_registered_as_metrics_plugin() -> None:
    """The processor is available under the 'distribution' type key."""
    assert PluginLoadedRegistry.get_metrics_registry()["distribution"] is DistributionProcessor


def test_compute_outputs_histogram_keys() -> None:
    """Per column: the valid-value count, the four histogram keys and the proportions, as plain values."""
    data = _data()
    proc = DistributionProcessor("ref_hist", _config())
    result = _run(proc, [pa.RecordBatch.from_pydict(data)])

    expected = {key for col in ("age", "income") for key in _keys(col)}
    assert set(result) == expected
    assert result["age_count"] == 1000
    assert isinstance(result["age_hist_edges"], list)
    assert isinstance(result["age_hist_underflow"], int)
    records = _records(result)
    assert sorted(records) == ["age", "income"]
    for col, rec in records.items():
        assert rec.sample_count == 1000
        assert rec.bins == 10
        np.testing.assert_allclose(rec.edges, proc.edges[col])
        np.testing.assert_array_equal(rec.counts, np.histogram(data[col], bins=proc.edges[col])[0])
        np.testing.assert_allclose(result[f"{col}_hist_proportions"], rec.counts / 1000)
        assert sum(result[f"{col}_hist_proportions"]) == pytest.approx(1.0)


def test_generated_metrics_literal() -> None:
    """Literal inputs give their count, histogram and proportions key names at startup."""
    names = DistributionProcessor("d", _config()).generated_metrics()
    assert names == [*_keys("age"), *_keys("income")]


def test_counts_on_uneven_edges() -> None:
    """Values are counted on explicit uneven edges; edge values and out-of-range values land as documented."""
    # 0 and 12 open their bin, 70 closes the last one (right edge inclusive); -5 and 80 are clipped.
    ages = [-5.0, 0.0, 11.9, 12.0, 30.0, 59.9, 60.0, 65.0, 70.0, 80.0]
    batch = pa.RecordBatch.from_pydict({"age": ages, "income": [5.0] * len(ages)})
    proc = DistributionProcessor("d", _edges_config())
    result = _run(proc, [batch])
    rec = _records(result)["age"]
    np.testing.assert_array_equal(rec.edges, _AGE_EDGES)
    np.testing.assert_array_equal(rec.counts, [3, 3, 4])
    assert (rec.underflow, rec.overflow) == (1, 1)
    assert result["age_hist_proportions"] == pytest.approx([0.3, 0.3, 0.4])
    assert _records(result)["income"].bins == 10


@pytest.mark.parametrize("config", [_config(), _edges_config()], ids=["ranges", "edges"])
def test_batch_invariance(config: dict[str, Any]) -> None:
    """One batch vs seven unequal batches give identical counts, on ranges and on explicit edges."""
    data = _data(2000)
    one = _records(_run(DistributionProcessor("d", config), [pa.RecordBatch.from_pydict(data)]))
    cuts = [0, 3, 50, 51, 400, 999, 1500, 2000]
    batches = [pa.RecordBatch.from_pydict({k: v[a:b] for k, v in data.items()}) for a, b in itertools.pairwise(cuts)]
    many = _records(_run(DistributionProcessor("d", config), batches))
    for col in ("age", "income"):
        np.testing.assert_array_equal(one[col].counts, many[col].counts)
        assert one[col].sample_count == many[col].sample_count


def test_out_of_range_warn_once(caplog: pytest.LogCaptureFixture) -> None:
    """Clipped values give one warning across batches and exact counts."""
    batches = [pa.RecordBatch.from_pydict({"age": [-1.0, 50.0, 150.0], "income": [5.0, 5.0, 5.0]}) for _ in range(4)]
    proc = DistributionProcessor("d", _config())
    with caplog.at_level(logging.WARNING, logger="dqm_ml_core.metrics.distribution"):
        result = _run(proc, batches)
    warnings = [r for r in caplog.records if "outside the declared histogram.ranges" in r.getMessage()]
    assert len(warnings) == 1
    assert "'age' (underflow=4, overflow=4)" in warnings[0].getMessage()
    rec = _records(result)["age"]
    assert (rec.underflow, rec.overflow) == (4, 4)
    assert rec.counts[0] == 4
    assert rec.counts[-1] == 4
    assert rec.counts.sum() == result["age_count"] == 12


def test_column_without_values(caplog: pytest.LogCaptureFixture) -> None:
    """A column with no numeric value gives an empty record, null proportions and a warning."""
    batch = pa.RecordBatch.from_pydict({"age": pa.array([None, None], type=pa.float64()), "income": [1.0, 2.0]})
    with caplog.at_level(logging.WARNING, logger="dqm_ml_core.metrics.distribution"):
        result = _run(DistributionProcessor("d", _config()), [batch])
    assert result["age_count"] == 0
    assert _records(result)["age"].counts.sum() == 0
    assert result["age_hist_proportions"] is None
    assert "column 'age' has no valid numeric values" in caplog.text


def test_reset_clears_accumulation_keeps_edges() -> None:
    """Reset starts a new selection; config-derived edges survive."""
    proc = DistributionProcessor("d", _config())
    edges_before = {k: v.copy() for k, v in proc.edges.items()}
    first = _records(_run(proc, [pa.RecordBatch.from_pydict(_data(100))]))
    assert first["age"].sample_count == 100
    proc.reset()
    for col, edges in edges_before.items():
        np.testing.assert_array_equal(proc.edges[col], edges)
    second = _records(_run(proc, [pa.RecordBatch.from_pydict({"age": [1.0, 2.0], "income": [3.0, 4.0]})]))
    assert second["age"].sample_count == 2


def test_reset_re_resolves_wildcards() -> None:
    """Wildcard resolution happens again at the first batch of the next selection."""
    proc = DistributionProcessor("d", _config(columns={"input": ["*"]}))
    _run(proc, [pa.RecordBatch.from_pydict(_data(10))])
    proc.reset()
    batches = [pa.RecordBatch.from_pydict({**_data(10), "extra": [0.0] * 10})]
    with pytest.raises(ValueError, match="without a range"):
        _run(proc, batches)
