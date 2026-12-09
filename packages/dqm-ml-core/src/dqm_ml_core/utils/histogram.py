"""Streaming histogram helpers shared by distribution-oriented processors.

Provides:

- :func:`to_numeric_series` — convert an Arrow column to numeric values
  (non-numeric entries coerced to NaN and dropped).
- :func:`clipped_histogram` — histogram on fixed edges where out-of-range
  values are clipped into the first/last bin and counted as under/overflow.
- :class:`HistogramRecord` and its metric keys (``{column}_hist_*``):
  :func:`histogram_keys`, :func:`histogram_to_metrics`,
  :func:`histogram_from_metrics`.

The same counting runs on both sides of a reference comparison (the
``distribution`` producer and a consumer comparing against its edges), so
both use these helpers.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa


def to_numeric_series(feature_array: pa.Array) -> pd.Series | None:
    """Convert a PyArrow column array to a numeric pandas Series with NaN handling.

    Args:
        feature_array: PyArrow array from the batch.

    Returns:
        Numeric pandas Series with NaN dropped, or None if no numeric value remains.
    """
    try:
        np_col = np.asarray(feature_array.to_numpy(zero_copy_only=False))
    except Exception:
        np_col = pd.Series(feature_array.to_pylist()).to_numpy(copy=True)
    numeric_values = pd.to_numeric(pd.Series(np_col), errors="coerce").dropna()
    return numeric_values if not numeric_values.empty else None


@dataclass(frozen=True)
class ClippedHistogram:
    """Result of :func:`clipped_histogram`.

    Attributes:
        counts: Bin counts (int64), out-of-range values included in the edge bins.
        underflow: Number of values below ``edges[0]``.
        overflow: Number of values above ``edges[-1]``.
    """

    counts: np.ndarray
    underflow: int
    overflow: int


def clipped_histogram(values: np.ndarray, edges: np.ndarray) -> ClippedHistogram:
    """Histogram ``values`` on fixed ``edges``, clipping out-of-range values.

    Values below ``edges[0]`` land in the first bin and are counted as
    underflow; values above ``edges[-1]`` land in the last bin and are
    counted as overflow (``-inf`` / ``+inf`` included). NaN must be removed
    beforehand. In-range values are binned exactly like ``np.histogram``
    (right edge of the last bin inclusive).

    Args:
        values: 1-D numeric values without NaN.
        edges: Strictly increasing bin edges (``bins + 1`` values).

    Returns:
        Counts and under/overflow.
    """
    arr = np.asarray(values, dtype=np.float64)
    low, high = float(edges[0]), float(edges[-1])
    underflow = int(np.count_nonzero(arr < low))
    overflow = int(np.count_nonzero(arr > high))
    if underflow or overflow:
        arr = np.clip(arr, low, high)
    counts = np.histogram(arr, bins=edges)[0].astype(np.int64)
    return ClippedHistogram(counts=counts, underflow=underflow, overflow=overflow)


HISTOGRAM_SUFFIXES: tuple[str, ...] = ("hist_edges", "hist_counts", "hist_underflow", "hist_overflow")
"""Key suffixes every histogram writes (``{column}_{suffix}``)."""


@dataclass(frozen=True)
class HistogramRecord:
    """Histogram of one column on one selection.

    Attributes:
        column: Column the histogram describes.
        edges: Bin edges, ``bins + 1`` strictly increasing float64 values.
        counts: Bin counts, ``bins`` non-negative int64 values. Out-of-range
            values are clipped into the edge bins and also counted in
            ``underflow`` / ``overflow``.
        underflow: Number of values below ``edges[0]`` (clipped into bin 0).
        overflow: Number of values above ``edges[-1]`` (clipped into the last bin).
    """

    column: str
    edges: np.ndarray
    counts: np.ndarray
    underflow: int = 0
    overflow: int = 0

    def __post_init__(self) -> None:
        """Normalise dtypes and validate shapes."""
        edges = np.asarray(self.edges, dtype=np.float64)
        counts = np.asarray(self.counts, dtype=np.int64)
        if edges.ndim != 1 or edges.shape[0] < 2:
            raise ValueError(f"histogram '{self.column}': edges must be 1-D with at least 2 values")
        if not np.all(np.diff(edges) > 0):
            raise ValueError(f"histogram '{self.column}': edges must be strictly increasing")
        if counts.ndim != 1 or counts.shape[0] != edges.shape[0] - 1:
            raise ValueError(
                f"histogram '{self.column}': expected {edges.shape[0] - 1} counts "
                f"(len(edges) - 1), got shape {counts.shape}"
            )
        if np.any(counts < 0) or self.underflow < 0 or self.overflow < 0:
            raise ValueError(f"histogram '{self.column}': counts must be non-negative")
        object.__setattr__(self, "edges", edges)
        object.__setattr__(self, "counts", counts)

    @property
    def bins(self) -> int:
        """Number of bins."""
        return int(self.counts.shape[0])

    @property
    def sample_count(self) -> int:
        """Number of values counted (clipped values included)."""
        return int(self.counts.sum())


def histogram_keys(column: str) -> list[str]:
    """Return the metric keys of the histogram of ``column``.

    Args:
        column: Input column name.

    Returns:
        The keys, e.g. ``age_hist_edges``, ``age_hist_counts``,
        ``age_hist_underflow``, ``age_hist_overflow``.
    """
    return [f"{column}_{suffix}" for suffix in HISTOGRAM_SUFFIXES]


def histogram_to_metrics(record: HistogramRecord) -> dict[str, Any]:
    """Return the metric keys of a histogram, as plain Python values.

    Args:
        record: The histogram.

    Returns:
        ``{column}_hist_edges``, ``_hist_counts``, ``_hist_underflow`` and
        ``_hist_overflow``.
    """
    col = record.column
    values: dict[str, Any] = {
        f"{col}_hist_edges": record.edges.tolist(),
        f"{col}_hist_counts": record.counts.tolist(),
        f"{col}_hist_underflow": int(record.underflow),
        f"{col}_hist_overflow": int(record.overflow),
    }
    return values


def histogram_from_metrics(column: str, values: Mapping[str, Any]) -> HistogramRecord:
    """Build the histogram of ``column`` from its metric keys.

    Args:
        column: Input column name.
        values: Metric values keyed by unprefixed key name (``age_hist_edges``).

    Returns:
        The validated histogram.

    Raises:
        ValueError: If a required key is missing or a value has the wrong
            shape or type; the message names the column and the key.
    """
    missing = [key for key in histogram_keys(column) if values.get(key) is None]
    if missing:
        raise ValueError(f"histogram '{column}': missing key(s) {missing}")
    try:
        return HistogramRecord(
            column=column,
            edges=values[f"{column}_hist_edges"],
            counts=values[f"{column}_hist_counts"],
            underflow=int(values[f"{column}_hist_underflow"]),
            overflow=int(values[f"{column}_hist_overflow"]),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"histogram '{column}' (keys {column}_hist_*): {exc}") from exc
