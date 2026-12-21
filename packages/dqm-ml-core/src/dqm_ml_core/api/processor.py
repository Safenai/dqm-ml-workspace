"""Base processor class.

This module contains the Processor base class that all
metrics, features, and gap processors must inherit from.
"""

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from dqm_ml_core.models.dataloaders import SeriesConfig

logger = logging.getLogger(__name__)


class Processor:
    """Base class for all Data Quality metrics, feature extractors, and gap processors.

    Provides shared initialization, failure-rate checking, and column resolution.
    Lifecycle methods are defined in the appropriate subclass:
    :class:`FeaturesProcessor`, :class:`MetricsProcessor`, or :class:`GapProcessor`.
    """

    def __init__(self, name: str, config: dict[str, Any] | None):
        """Initialize the processor.

        Args:
            name: Unique name of the processor instance.
            config: Configuration dictionary (optional).
        """
        self.name = name
        config = config or {}
        self.config = config
        self.errors_config = None
        self.compute_device: str = "cpu"
        self.compute_seed: int | None = None
        # Threads a processor may use to compute in parallel (set by the job from compute.threads;
        # None: no cap).
        self.compute_threads: int | None = 1
        # Largest loader batch_size of the job (set by the job; None outside a job).
        self.compute_batch_size: int | None = None
        self._failure_count = 0
        self._total_count = 0

        self.input_columns: list[str] = []
        self.exclude_columns: list[str] | None = None
        self.columns_config = None
        if "columns" in self.config and isinstance(self.config["columns"], dict):
            from dqm_ml_core.models.columns import ColumnsConfig

            self.columns_config = ColumnsConfig.model_validate(self.config["columns"])
            self.input_columns = self.columns_config.input
            self.exclude_columns = self.columns_config.exclude
        from dqm_ml_core.utils.matching import excluded_literals

        for column in excluded_literals(self.input_columns, self.exclude_columns):
            logger.warning("[%s] column '%s' is listed in columns.input and removed by columns.exclude", name, column)

    def resolve_input(self, available: list[str]) -> list[str]:
        """Resolve ``columns.input`` against the available columns, then remove ``columns.exclude``.

        Names are kept as written (a missing one is reported where it is
        read), patterns expand to the matching available columns, in their
        order. An empty ``input`` takes every available column.

        Args:
            available: Column names of the batch and of the features computed before.

        Returns:
            The columns the processor reads.
        """
        from dqm_ml_core.utils.matching import resolve_include_exclude

        return resolve_include_exclude(self.input_columns or None, self.exclude_columns, available)

    def _check_failure_rate(self) -> None:
        if self.errors_config and self.errors_config.max_failure_rate is not None and self._total_count > 0:
            failure_rate = self._failure_count / self._total_count
            if failure_rate > self.errors_config.max_failure_rate:
                raise RuntimeError(
                    f"[{self.name}] Failure rate {failure_rate:.1%} ({self._failure_count} of "
                    f"{self._total_count} images) exceeds max {self.errors_config.max_failure_rate:.1%}"
                )

    def needed_columns(self) -> list[str]:
        """Return the list of raw input columns required for processing.

        Returns:
            A list of column names.
        """
        return self.input_columns

    def reset(self) -> None:
        """Reset per-selection state between dataselections.

        Processors that cache per-selection state (e.g. histogram bin
        edges in RepresentativenessProcessor) MUST override this to
        clear that state.  Called by DatasetJob after each selection.
        """

    def use_id_column(self, column: str | None) -> None:
        """Receive the ``id_column`` of the loader of the next selection.

        Called by DatasetJob before each selection. Default: ignored.

        Args:
            column: The loader's ``id_column``, or None when it sets none.
        """

    def use_decoders(self, decoders: dict[str, Any]) -> None:
        """Receive the ``decoders`` of the loader of the next selection.

        Called by DatasetJob before each selection. Default: ignored.

        Args:
            decoders: The loader's ``decoders`` entries, keyed by column.
        """

    def use_selection(self, name: str) -> None:
        """Receive the name of the next selection.

        Called by DatasetJob before each selection, as :meth:`use_id_column`.
        Default: ignored.

        Args:
            name: The selection's name, as in the metrics output.
        """

    def use_series(self, series: "SeriesConfig | None") -> None:
        """Receive the ``series`` block of the loader of the next selection.

        Called by DatasetJob before each selection, as :meth:`use_id_column`.
        On a series selection each batch row is a Sample (a Window or a whole
        Series) and each channel a list column (see
        :mod:`dqm_ml_core.utils.series`). Default: ignored.

        Args:
            series: The loader's ``series`` block (Series id column, timestep
                column, channels, ``read_window``, Sample), or None on a row
                selection.
        """

    def check_series_loader(self, loader: str, series: "SeriesConfig") -> None:
        """Check the processor's settings against a series loader.

        Called by DatasetJob once per series loader, at startup, before any
        row is read. Default: nothing to check.

        Args:
            loader: Name of the loader.
            series: The loader's ``series`` block.
        """

    def check_row_loader(self, loader: str) -> None:
        """Check the processor's settings against a loader without ``series``.

        Called by DatasetJob once per loader without a ``series`` block, at
        startup, before any row is read. Default: nothing to check (a Series
        processor refuses such a loader).

        Args:
            loader: Name of the loader.
        """

    def check_loader_batch_size(self, loader: str, batch_size: int) -> None:
        """Check the processor's settings against a loader's ``batch_size``.

        Called by DatasetJob once per loader, at startup, before any row is
        read. Default: nothing to check.

        Args:
            loader: Name of the loader.
            batch_size: The loader's configured ``batch_size`` (its default when unset).
        """
