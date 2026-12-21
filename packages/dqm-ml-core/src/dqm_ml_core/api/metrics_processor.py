"""Metrics processor base class.

This module contains the MetricsProcessor base class that all
metric computation processors must inherit from.
"""

import logging
from typing import TYPE_CHECKING, Any

import pyarrow as pa
from typing_extensions import override

from dqm_ml_core.api.processor import Processor
from dqm_ml_core.utils.matching import has_pattern

if TYPE_CHECKING:
    from dqm_ml_core.models.dataloaders import SeriesConfig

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

    _series_channels: frozenset[str] = frozenset()
    """The channel columns of the current series selection, left out of the metrics (empty on rows)."""

    _channels_reported = False

    @override
    def check_series_loader(self, loader: str, series: "SeriesConfig") -> None:
        """Refuse a channel named in ``columns.input``: on Series a channel holds whole Samples, not one value per row.

        Args:
            loader: Name of the series loader.
            series: Its ``series`` block.

        Raises:
            ValueError: Naming the processor, the channel and the loader.
        """
        for column in self.input_columns:
            if not has_pattern(column) and column in series.channels:
                raise ValueError(
                    f"[{self.name}] columns.input names '{column}', a channel of series loader '{loader}': on a "
                    "series selection a channel holds the values of a whole Sample, not one value per row. A job "
                    "with a series loader refuses it for every loader: run this metric on the step rows in a "
                    "separate job, with a loader without series:, or on the Series Features"
                )

    @override
    def use_series(self, series: "SeriesConfig | None") -> None:
        """Leave the channel columns of a series selection out of the columns this metric reads.

        Args:
            series: The loader's ``series`` block, or None on a row selection.
        """
        self._series_channels = frozenset(series.channels) if series is not None else frozenset()
        self._channels_reported = False

    @override
    def resolve_input(self, available: list[str]) -> list[str]:
        """Resolve ``columns.input`` as :meth:`Processor.resolve_input`, without the channels of a series selection.

        A pattern or an empty ``input`` matching channels skips them, with one
        warning per selection.

        Args:
            available: Column names of the batch and of the features computed before.

        Returns:
            The columns the processor reads.
        """
        resolved = super().resolve_input(available)
        if not self._series_channels:
            return resolved
        channels = [column for column in resolved if column in self._series_channels]
        if channels and not self._channels_reported:
            logger.warning(
                f"[{self.name}] channel columns {channels} left out: on a series selection they hold the values of "
                "whole Samples; metrics read the scalar columns"
            )
            self._channels_reported = True
        return [column for column in resolved if column not in self._series_channels]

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
