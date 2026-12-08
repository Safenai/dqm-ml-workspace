"""Unit tests for the shared streaming-histogram helpers.

Covers the fixed-edges histogram (equal to ``np.histogram`` in range),
out-of-range clipping with exact under/overflow counts, and the histogram
record with its metric keys.
"""

from typing import Any

from dqm_ml_core.utils.histogram import (
    HistogramRecord,
    clipped_histogram,
    histogram_from_metrics,
    histogram_keys,
    histogram_to_metrics,
    to_numeric_series,
)
import numpy as np
import pyarrow as pa
import pytest
from tests.utils.seeds import get_test_seed

_EDGES = np.linspace(0.0, 10.0, 11)


def test_clipped_histogram_matches_numpy_in_range() -> None:
    """In-range data gives exactly np.histogram counts, no under/overflow."""
    rng = np.random.default_rng(get_test_seed())
    values = rng.uniform(0.0, 10.0, 5000)
    values[:3] = [0.0, 10.0, 5.0]  # both outer edges included
    hist = clipped_histogram(values, _EDGES)
    np.testing.assert_array_equal(hist.counts, np.histogram(values, bins=_EDGES)[0])
    assert hist.counts.dtype == np.int64
    assert (hist.underflow, hist.overflow) == (0, 0)


def test_clipped_histogram_clips_out_of_range() -> None:
    """Out-of-range values land in the edge bins and are counted exactly."""
    values = np.array([-5.0, -np.inf, -0.1, 0.5, 9.5, 10.0, 10.1, 42.0, np.inf])
    hist = clipped_histogram(values, _EDGES)
    assert hist.underflow == 3
    assert hist.overflow == 3
    assert hist.counts[0] == 4  # 3 underflow + 0.5
    assert hist.counts[-1] == 5  # 9.5, 10.0 + 3 overflow
    assert hist.counts.sum() == values.shape[0]


def test_to_numeric_series_drops_non_numeric() -> None:
    """Non-numeric and null entries are dropped; all-invalid gives None."""
    result = to_numeric_series(pa.array(["1.5", "x", None, "3"]))
    assert result is not None
    assert result.tolist() == [1.5, 3.0]
    assert to_numeric_series(pa.array([None, None], type=pa.float64())) is None


def _record(**overrides: Any) -> HistogramRecord:
    """Build a valid 3-bin histogram record with optional overrides."""
    fields: dict[str, Any] = {
        "column": "age",
        "edges": [0.0, 1.0, 2.0, 3.0],
        "counts": [3, 4, 3],
    }
    fields.update(overrides)
    return HistogramRecord(**fields)


class TestHistogramRecord:
    """The histogram record validates shapes and normalizes dtypes."""

    def test_shapes_and_dtypes(self) -> None:
        """len(edges) == bins + 1, len(counts) == bins, dtypes normalised."""
        rec = _record()
        assert rec.bins == 3
        assert rec.edges.shape == (rec.bins + 1,)
        assert rec.counts.shape == (rec.bins,)
        assert rec.edges.dtype == np.float64
        assert rec.counts.dtype == np.int64

    def test_sample_count_is_sum_of_counts(self) -> None:
        """sample_count counts every value, clipped ones included."""
        assert _record(underflow=2, overflow=1).sample_count == 10

    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            ({"counts": [1, 2]}, "expected 3 counts"),
            ({"edges": [0.0]}, "at least 2"),
            ({"edges": [0.0, 2.0, 1.0, 3.0]}, "strictly increasing"),
            ({"counts": [1, -1, 2]}, "non-negative"),
            ({"underflow": -1}, "non-negative"),
        ],
    )
    def test_rejects_invalid(self, overrides: dict[str, Any], match: str) -> None:
        """Malformed histogram records raise."""
        with pytest.raises(ValueError, match=match):
            _record(**overrides)


class TestHistogramKeys:
    """Histograms convert to and from ordinary metric keys."""

    def test_key_names(self) -> None:
        """Four keys, prefixed by the column."""
        assert histogram_keys("age") == ["age_hist_edges", "age_hist_counts", "age_hist_underflow", "age_hist_overflow"]

    def test_round_trip(self) -> None:
        """to_metrics then from_metrics gives the same histogram, with exactly the four keys."""
        rec = _record(underflow=1, overflow=2)
        values = histogram_to_metrics(rec)
        assert sorted(values) == sorted(histogram_keys("age"))
        assert all(isinstance(v, (list, int)) for v in values.values())
        back = histogram_from_metrics("age", values)
        np.testing.assert_array_equal(back.edges, rec.edges)
        np.testing.assert_array_equal(back.counts, rec.counts)
        assert (back.underflow, back.overflow) == (1, 2)

    def test_missing_required_key_names_it(self) -> None:
        """A missing or null required key is named in the error."""
        values = histogram_to_metrics(_record())
        values["age_hist_counts"] = None
        with pytest.raises(ValueError, match=r"histogram 'age': missing key\(s\) \['age_hist_counts'\]"):
            histogram_from_metrics("age", values)

    @pytest.mark.parametrize(
        ("key", "value", "match"),
        [
            ("age_hist_counts", [1, 2], "expected 3 counts"),
            ("age_hist_edges", [0.0, 2.0, 1.0, 3.0], "strictly increasing"),
            ("age_hist_counts", [1, -1, 2], "non-negative"),
        ],
    )
    def test_invalid_value_names_column_and_keys(self, key: str, value: Any, match: str) -> None:
        """A wrong shape or value names the column and its keys."""
        values = histogram_to_metrics(_record())
        values[key] = value
        with pytest.raises(ValueError, match=rf"histogram 'age' \(keys age_hist_\*\).*{match}"):
            histogram_from_metrics("age", values)
