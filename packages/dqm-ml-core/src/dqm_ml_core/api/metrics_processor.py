"""Metrics processor base class.

This module contains the MetricsProcessor base class that all
metric computation processors must inherit from.
"""

import logging
from typing import Any

import pyarrow as pa

from dqm_ml_core.api.processor import Processor

logger = logging.getLogger(__name__)


class MetricsProcessor(Processor):
    """Base class for all metric computation processors.

    Metric processors compute dataset-level scores (e.g., completeness,
    diversity, representativeness). The primary lifecycle methods are
    ``select_columns`` (per-batch column selection), ``compute_batch_metric``
    (batch aggregation), and ``compute`` (final dataset-level computation).
    """

    selected_columns: list[str] | None = None
    """Columns resolved on the last batch by :meth:`select_columns` (None before the first batch)."""

    def analyzed_columns(self) -> list[str]:
        """Return the columns resolved on the last batch, or ``columns.input`` as written before any batch."""
        return list(self.selected_columns) if self.selected_columns is not None else list(self.input_columns)

    def generated_metrics(self) -> list[str]:
        """Return the names of the final metrics produced by this processor.

        Returns:
            A list of metric names.
        """
        outputs = getattr(self, "output_metrics", {})
        return list(outputs.values())

    def resolve_columns(self, batch: pa.RecordBatch, prev_features: dict[str, pa.Array]) -> list[str]:
        """Resolve the input patterns against the batch columns and the generated features.

        A wildcard can match a column of the batch or a feature computed by a
        preceding processor; literal names are returned as written.

        Args:
            batch: The input pyarrow RecordBatch.
            prev_features: Features already computed by preceding processors.

        Returns:
            The resolved column names, batch columns first.
        """
        available = list(dict.fromkeys([*batch.schema.names, *prev_features]))
        return self.resolve_input(available)

    def select_columns(self, batch: pa.RecordBatch, prev_features: dict[str, pa.Array]) -> dict[str, pa.Array]:
        """Select relevant columns from a raw batch for metric computation.

        Columns are resolved by :meth:`resolve_columns`. Generated columns are
        not returned here: the job hands them to the metric with the batch
        features.

        Args:
            batch: The input pyarrow RecordBatch.
            prev_features: Features already computed by preceding processors.

        Returns:
            A dictionary mapping column names to pyarrow Arrays.
        """
        features = {}
        available = batch.schema.names
        cols = self.resolve_columns(batch, prev_features)
        self.selected_columns = cols

        for col in cols:
            if col in prev_features:
                continue

            if col not in available:
                if self.errors_config and self.errors_config.policy("tabular", "on_missing_column") == "fail_fast":
                    raise KeyError(f"Column '{col}' not found in batch")
                logger.warning(f"[{self.name}] column '{col}' not found in batch")
                continue
            features[col] = batch.column(col)

        return features

    def compute_batch_metric(self, features: dict[str, pa.Array]) -> dict[str, pa.Array]:
        """Aggregate features into intermediate statistics for the current batch.

        This method is critical for scalability. It should return a compact
        representation of the data (e.g., partial sums) that can be
        efficiently combined later.

        Args:
            features: Dictionary of feature arrays computed on the batch.

        Returns:
            A dictionary of aggregated statistics.
        """
        return {}

    def compute(self, batch_metrics: dict[str, pa.Array]) -> dict[str, Any]:  # NOSONAR
        """Perform the final dataset-level metric calculation.

        Args:
            batch_metrics: The aggregated intermediate statistics from all batches.

        Returns:
            A dictionary containing the final metrics.
        """
        # SonarQube raises a warning because batch_metrics is not used.
        # It is irrelevant because compute is implemented in child classes which use batch_metrics.
        return {}
