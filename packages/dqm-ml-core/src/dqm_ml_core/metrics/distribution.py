"""Distribution processor: produces reference histograms as metrics.

This module contains the DistributionProcessor class, which computes one
histogram per (selection, column) on declared bins (a range or explicit edges). The histograms are returned by
:meth:`compute` as ordinary metric keys (``{col}_hist_edges`` …), which the
job writes to ``metrics.outputs`` like any metric. The processor never
opens a file.
"""

import logging
from typing import Any

import numpy as np
import pyarrow as pa

# COMPATIBILITY : from typing import Any, override # When support of 3.11 will be removed
from typing_extensions import override

from dqm_ml_core.api.metrics_processor import MetricsProcessor
from dqm_ml_core.models.processors import DistributionProcessorConfig, check_range_columns
from dqm_ml_core.utils.histogram import (
    HistogramRecord,
    clipped_histogram,
    histogram_keys,
    histogram_to_metrics,
    to_numeric_series,
)

logger = logging.getLogger(__name__)


class DistributionProcessor(MetricsProcessor):
    """Computes histograms on declared bins to be reused as a reference.

    For each input column, values are converted to numbers (non-numeric
    and null values are ignored), clipped into the declared bins
    (out-of-range values land in the first/last bin and are counted as
    underflow/overflow), and counted on the column's bins: ``bins``
    equal-width bins between ``min`` and ``max``, or the explicit ``edges``.

    Outputs per selection, in the metrics table:
      - ``{col}_count``: valid values per column;
      - ``{col}_hist_edges``, ``{col}_hist_counts``, ``{col}_hist_underflow``,
        ``{col}_hist_overflow`` (see :func:`histogram_to_metrics`);
      - ``{col}_hist_proportions``: the counts divided by their total (null
        when the column has no valid value).
    """

    def __init__(self, name: str = "distribution", config: dict[str, Any] | None = None) -> None:
        """Initialize the distribution processor.

        Args:
            name: Name of the processor.
            config: Configuration dictionary validated by
                :class:`~dqm_ml_core.models.processors.DistributionProcessorConfig`.
        """
        super().__init__(name, config)
        cfg = DistributionProcessorConfig.model_validate({**self.config, "name": self.name})
        self.range_columns = cfg.histogram.range_columns()
        self._edges: dict[str, np.ndarray] = {
            column: np.asarray(edges, dtype=np.float64) for column, edges in cfg.histogram.column_edges().items()
        }
        self._literal_columns = cfg.has_literal_columns()
        self._columns: list[str] | None = list(cfg.columns.input) if self._literal_columns else None

    @property
    def edges(self) -> dict[str, np.ndarray]:
        """Return the fixed bin edges per column (derived from the config)."""
        return self._edges

    @override
    def generated_metrics(self) -> list[str]:
        """Return the metric columns generated in the metrics table.

        Returns:
            Per input column, ``{col}_count`` and its histogram keys (empty
            until wildcards are resolved).
        """
        names: list[str] = []
        for col in self._columns or []:
            names.extend([f"{col}_count", *histogram_keys(col), f"{col}_hist_proportions"])
        return names

    @override
    def select_columns(self, batch: pa.RecordBatch, prev_features: dict[str, pa.Array]) -> dict[str, pa.Array]:
        """Select input columns; resolve and check wildcard inputs on the first batch of a selection.

        Args:
            batch: The input pyarrow RecordBatch.
            prev_features: Features already computed by preceding processors.

        Returns:
            A dictionary mapping column names to pyarrow Arrays.

        Raises:
            ValueError: If resolved columns differ from ``histogram.ranges``.
        """
        if self._columns is None:
            available = list(dict.fromkeys([*batch.schema.names, *prev_features]))
            resolved = self.resolve_input(available)
            try:
                check_range_columns(resolved, self.range_columns)
            except ValueError as exc:
                raise ValueError(f"[{self.name}] {exc}") from exc
            self._columns = resolved
        return super().select_columns(batch, prev_features)

    @override
    def compute_batch_metric(self, features: dict[str, pa.Array]) -> dict[str, pa.Array]:
        """Count values of each column on its fixed edges for this batch.

        Args:
            features: Dictionary of column arrays from this batch.

        Returns:
            Per column: ``{col}_count``, ``{col}_hist`` (fixed-size list),
            ``{col}_underflow`` and ``{col}_overflow``.
        """
        batch_metrics: dict[str, pa.Array] = {}
        for col in self._columns or []:
            if col not in features:
                logger.warning(f"[{self.name}] column '{col}' not found in batch")
                continue
            numeric_values = to_numeric_series(features[col])
            if numeric_values is None:
                continue
            values = numeric_values.to_numpy(dtype=np.float64)
            hist = clipped_histogram(values, self._edges[col])
            batch_metrics[f"{col}_count"] = pa.array([values.shape[0]], type=pa.int64())
            batch_metrics[f"{col}_hist"] = pa.FixedSizeListArray.from_arrays(
                pa.array(hist.counts, type=pa.int64()), list_size=hist.counts.shape[0]
            )
            batch_metrics[f"{col}_underflow"] = pa.array([hist.underflow], type=pa.int64())
            batch_metrics[f"{col}_overflow"] = pa.array([hist.overflow], type=pa.int64())
        return batch_metrics

    @staticmethod
    def _sum(batch_metrics: dict[str, pa.Array], key: str) -> int:
        """Sum an int64 per-batch scalar metric (0 when absent)."""
        if key not in batch_metrics:
            return 0
        return int(np.sum(batch_metrics[key].to_numpy(zero_copy_only=False)))

    def _column_record(self, col: str, batch_metrics: dict[str, pa.Array]) -> tuple[HistogramRecord, int]:
        """Aggregate the batch statistics of one column into a histogram and its valid-value count."""
        hist_key = f"{col}_hist"
        n_bins = self._edges[col].shape[0] - 1
        if hist_key in batch_metrics:
            flat = batch_metrics[hist_key].flatten().to_numpy(zero_copy_only=False)
            counts = np.asarray(flat, dtype=np.int64).reshape(-1, n_bins).sum(axis=0)
        else:
            counts = np.zeros(n_bins, dtype=np.int64)
        total = self._sum(batch_metrics, f"{col}_count")
        return HistogramRecord(
            column=col,
            edges=self._edges[col],
            counts=counts,
            underflow=self._sum(batch_metrics, f"{col}_underflow"),
            overflow=self._sum(batch_metrics, f"{col}_overflow"),
        ), total

    def _warn_out_of_range(self, records: list[HistogramRecord]) -> None:
        """Log one warning per selection listing columns with clipped values."""
        clipped = [
            f"'{r.column}' (underflow={r.underflow}, overflow={r.overflow})"
            for r in records
            if r.underflow or r.overflow
        ]
        if clipped:
            logger.warning(
                f"[{self.name}] values outside the declared histogram.ranges were clipped into "
                f"the edge bins: {', '.join(clipped)}"
            )

    @override
    def compute(self, batch_metrics: dict[str, pa.Array] | None = None) -> dict[str, Any]:
        """Aggregate batch counts into one histogram record per column.

        Args:
            batch_metrics: Concatenated batch-level statistics of the selection.

        Returns:
            Per column, ``{col}_count``, the ``{col}_hist_*`` keys and
            ``{col}_hist_proportions``.
        """
        batch_metrics = batch_metrics or {}
        records: list[HistogramRecord] = []
        results: dict[str, Any] = {}
        for col in self._columns or []:
            record, total = self._column_record(col, batch_metrics)
            if total == 0:
                logger.warning(f"[{self.name}] column '{col}' has no valid numeric values")
            records.append(record)
            results[f"{col}_count"] = total
            results.update(histogram_to_metrics(record))
            results[f"{col}_hist_proportions"] = _proportions(record.counts)
        self._warn_out_of_range(records)
        return results

    @override
    def reset(self) -> None:
        """Clear per-selection state (wildcard resolution); keep configured edges."""
        if not self._literal_columns:
            self._columns = None


def _proportions(counts: np.ndarray) -> list[float] | None:
    """Return ``counts`` divided by their total, or ``None`` when the total is 0."""
    total = int(counts.sum())
    if total == 0:
        return None
    return [float(share) for share in counts / total]
