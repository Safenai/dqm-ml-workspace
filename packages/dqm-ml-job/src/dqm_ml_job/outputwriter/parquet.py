"""Parquet output writer for persisting pipeline results.

This module contains the ParquetOutputWriter class that writes
metrics and features to Parquet files.
"""

from collections import Counter
import json
import logging
import os
from pathlib import Path
from typing import Any

from dqm_ml_core.models.global_ import StorageConfig
from dqm_ml_core.models.outputs import ParquetOutputConfig
import pyarrow as pa
import pyarrow.parquet as pq

from dqm_ml_job.outputwriter.metric_columns import build_metric_column
from dqm_ml_job.utils.s3 import get_s3_filesystem

logger = logging.getLogger(__name__)


ID_COLUMNS_METADATA = b"dqm_ml.id_columns"
"""Metadata key of the loader → ``id_column`` map in a features output file."""


def _is_dunder(name: str) -> bool:
    """Return True for internal ``__name__`` channel keys."""
    return name.startswith("__") and name.endswith("__")


class ParquetOutputWriter:
    """Output writer that saves processed features to a Parquet file."""

    def __init__(self, name: str, config: dict[str, Any] | None = None):
        """Initialize a ParquetOutputWriter.

        Args:
            name: Unique name for this output writer.
            config: Configuration dictionary with keys:
                - path_pattern (str): Output file path format string.
                - columns (List[str]): Columns to save.
                - storage (bool or dict, optional): Storage configuration.
                  If dict with type "s3", can contain access_key, secret_key, and endpoint_override.

        Raises:
            ValueError: If required config keys are missing.
        """
        cfg = ParquetOutputConfig.model_validate(config or {})

        self.path_pattern = cfg.path_pattern
        self.columns = list(cfg.columns)
        self.exclude = list(cfg.exclude)
        self.name = name
        self.s3_filesystem = None

        self._accumulate = "{}" not in self.path_pattern
        self._accumulated_tables: list[pa.Table] = []
        self.id_columns: dict[str, str] = {}
        """Loader name → its ``id_column``, written in the file metadata."""
        self.bucket_name = None
        storage_cfg = cfg.storage
        if storage_cfg:
            storage_config = StorageConfig.model_validate(storage_cfg)
            if storage_config.type == "s3":
                self.s3_filesystem = get_s3_filesystem(storage_config)
                self.bucket_name = storage_config.bucket

    def write_metrics_dict(self, metrics_dict: dict[str, dict[str, dict[str, Any]]]) -> None:
        """Aggregate and write dataset-level metrics for all selections.

        One row per selection. The columns are the union of the metric names
        of every selection, in first-seen order; a selection without a
        metric gets a null cell. List values (histograms, fits) become list
        columns (see :func:`~dqm_ml_job.outputwriter.metric_columns.build_metric_column`);
        internal ``__name__`` keys are never written.

        Args:
            metrics_dict: Map of selection names to their per-processor
                metric subtrees ({processor name: {metric: value}}).
        """
        if len(metrics_dict) <= 0:
            return
        logger.debug(f"Writing metrics for the {len(metrics_dict)} sample selections")
        keys = list(metrics_dict.keys())
        flat = {sel: self._flatten_selection_metrics(subtrees) for sel, subtrees in metrics_dict.items()}
        metric_names = list(dict.fromkeys(name for sel in keys for name in flat[sel]))
        metrics_table = {"selection": pa.array(keys)}
        for metric_name in metric_names:
            metrics_table[metric_name] = build_metric_column([flat[sel].get(metric_name) for sel in keys])
        self.write_table("", metrics_table)

    @staticmethod
    def _flatten_selection_metrics(subtrees: dict[str, dict[str, Any]]) -> dict[str, Any]:
        """Flatten per-processor metric subtrees into a single-level mapping.

        Internal ``__name__`` channels are dropped.  A metric name emitted
        by a single processor keeps its name (single-processor output is
        unchanged); a name emitted by several processors — e.g.
        ``_metadata`` from both Completeness and Representativeness — is
        prefixed with the processor name (leading marker underscores are
        dropped: ``_metadata`` becomes ``{processor}_metadata``) so
        neither value is silently lost.

        Args:
            subtrees: Per-processor metric dictionaries for one selection.

        Returns:
            Flat metric dictionary for the selection.
        """
        counts: Counter[str] = Counter()
        for metrics in subtrees.values():
            counts.update(k for k in metrics if not _is_dunder(k))
        flat: dict[str, Any] = {}
        for proc_name, metrics in subtrees.items():
            for metric_name, value in metrics.items():
                if _is_dunder(metric_name):
                    continue
                key = f"{proc_name}_{metric_name.lstrip('_')}" if counts[metric_name] > 1 else metric_name
                flat[key] = value
        return flat

    def _format_filename(self, path_pattern: str, part: int | None = None) -> str:
        """Format the output filename from the path pattern and optional part."""
        if part is None:
            return self.path_pattern.format(path_pattern, "")
        if self.path_pattern.count("{}") == 1 and part > 0:
            # No placeholder for the part: later parts get a suffix instead of overwriting the first.
            name = Path(self.path_pattern.format(path_pattern))
            return str(name.with_name(f"{name.stem}-{part}{name.suffix}"))
        return self.path_pattern.format(path_pattern, part)

    def _write_local(self, table: pa.Table, filename: str) -> None:
        """Write a table to a local file, creating the parent directory if needed."""
        output_dir = Path(filename).parent
        if not Path.exists(output_dir):
            logger.info(f"Creating output directory: {output_dir}")
            Path.mkdir(output_dir, parents=True, exist_ok=True)
        pq.write_table(table, filename)
        logger.info(f"Wrote output table to {filename}")

    def write_table(
        self,
        path_pattern: str,
        features_array: dict[str, Any],
        part: int | None = None,
    ) -> None:
        """Write a table of features or metrics to a Parquet file.

        Handles directory creation if the target path doesn't exist
        (for local writes).

        Args:
            path_pattern: Identifier for the data destination.
            features_array: Map of column names to pyarrow Arrays.
            part: Optional partition index for chunked output.
        """
        for key in self.columns:
            if key not in features_array:
                logger.error(f"Missing {key} in features for output")

        table = pa.table(features_array)
        # Accumulate mode: buffer the tables for a single flush at the end
        if self._accumulate:
            self._accumulated_tables.append(table)
            return

        table = self._with_metadata(table)
        filename = self._format_filename(path_pattern, part)
        if self.s3_filesystem is not None:
            self._write_to_s3(table, filename)
        else:
            self._write_local(table, filename)

    def flush(self) -> None:
        """Write all accumulated features to the output file.

        Called after all selections have been processed in accumulate mode.
        Does nothing if there are no accumulated features or if not
        in accumulate mode.
        """
        if not self._accumulated_tables:
            return

        # Selections may differ in columns (each loader keeps its id column name): missing ones are null.
        table = self._with_metadata(pa.concat_tables(self._accumulated_tables, promote_options="default"))
        filename = self.path_pattern

        if self.s3_filesystem is not None:
            s3_path = self._get_s3_path(filename)
            pq.write_table(table, s3_path, filesystem=self.s3_filesystem)
            logger.info(f"Wrote accumulated output table to S3: {s3_path}")
        else:
            self._write_local(table, filename)

        self._accumulated_tables.clear()

    def _with_metadata(self, table: pa.Table) -> pa.Table:
        """Add the loader → id column map to the table metadata."""
        extra = {}
        if self.id_columns:
            extra[ID_COLUMNS_METADATA] = json.dumps(self.id_columns).encode()
        if not extra:
            return table
        return table.replace_schema_metadata({**(table.schema.metadata or {}), **extra})

    def _get_s3_path(self, file_path: str) -> str:
        """Construct an S3 path by combining the bucket name with a file path.

        Args:
            file_path: The file path within the bucket.

        Returns:
            str: The full S3 path in format "bucket_name/file_path".
        """
        bucket_name = self.bucket_name
        if bucket_name is None:
            bucket_name = os.getenv("S3_BUCKET_NAME", "")
        return bucket_name + "/" + file_path

    def _write_to_s3(self, table: pa.Table, filename: str) -> None:
        """Write a PyArrow table to S3.

        Args:
            table: The table to write.
            filename: The file path within the bucket.
        """
        s3_path = self._get_s3_path(filename)
        try:
            pq.write_table(table, s3_path, filesystem=self.s3_filesystem)
            logger.info(f"Wrote output table to S3: {s3_path}")
        except Exception:
            logger.exception("Failed to write to S3")
            raise
