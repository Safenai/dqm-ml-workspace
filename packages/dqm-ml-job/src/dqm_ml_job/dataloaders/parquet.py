"""Parquet data loader for reading Parquet files.

This module contains the ParquetDataLoader and ParquetDataSelection classes
for loading and iterating over Parquet file data.
"""

import fnmatch
import logging
from pathlib import Path
from typing import Any

from dqm_ml_core.models.dataloaders import DataLoaderConfig
from dqm_ml_core.models.global_ import ErrorsConfig, StorageConfig
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

# COMPATIBILITY : from typing import Any, override # When support of 3.11 will be removed
from typing_extensions import override

from dqm_ml_job.dataloaders.columns import batch_columns
from dqm_ml_job.dataloaders.files import LoaderFiles
from dqm_ml_job.dataloaders.id_column import check_id_column_exists, check_no_null_id
from dqm_ml_job.dataloaders.image_columns import check_decoder_columns_exist, read_path_columns
from dqm_ml_job.dataloaders.proto import DataSelection
from dqm_ml_job.dataloaders.read_errors import loader_errors, on_missing_data_file
from dqm_ml_job.dataloaders.split import resolve_split_values
from dqm_ml_job.utils.s3 import resolve_bucket_path

logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE: int = DataLoaderConfig.model_fields["batch_size"].default
"""Rows per batch when the configuration does not set ``batch_size``."""


def _fnmatch_to_regex(pattern: str) -> str:
    """Convert fnmatch pattern to regex pattern.

    Args:
        pattern: fnmatch pattern with * and ? wildcards.

    Returns:
        Regex pattern string.
    """
    return fnmatch.translate(pattern)


def _match_wildcard_arrow(col_expr: Any, patterns: list[str]) -> Any:
    """Return pyarrow expression for wildcard matching.

    Args:
        col_expr: pyarrow field expression.
        patterns: List of fnmatch patterns.

    Returns:
        pyarrow compute expression for OR of all patterns.
    """
    regex_patterns = [_fnmatch_to_regex(p) for p in patterns]
    # Combine with OR
    combined_regex = "|".join(f"({p})" for p in regex_patterns)
    return pc.match_substring_regex(col_expr, combined_regex)


def _resolve_pyarrow_type(type_name: str) -> Any:
    """Map TransformType string to pyarrow DataType."""
    import pyarrow as pa

    mapping = {
        "int32": pa.int32(),
        "int64": pa.int64(),
        "float32": pa.float32(),
        "float64": pa.float64(),
        "bool": pa.bool_(),
        "str": pa.utf8(),
        "categorical": pa.dictionary(pa.int32(), pa.utf8()),
    }
    return mapping[type_name]


class ParquetDataSelection(DataSelection):
    """A specific selection of data from a Parquet dataset.

    This class represents a filtered subset of a Parquet dataset
    and provides an iterator over PyArrow RecordBatches.

    Attributes:
        name: Name identifier for this selection.
        path: Path to the Parquet file or directory.
        batch_size: Number of rows per batch.
        threads: Number of threads for parallel reading.
        filters_dict: Optional dictionary of column filters to apply.
        filesystem: Optional PyArrow filesystem for reading.
        decoders: Columns holding bytes or file paths, keyed by column.
        transforms: List of transform configs (column cast operations).
        storage_config: Optional storage configuration for bucket resolution.
    """

    def __init__(
        self,
        name: str,
        path: str,
        batch_size: int = DEFAULT_BATCH_SIZE,
        threads: int = 4,
        filters_dict: dict[str, Any] | None = None,
        filesystem: Any | None = None,
        decoders: list[dict[str, Any]] | None = None,
        transforms: list[dict[str, Any]] | None = None,
        storage_config: StorageConfig | None = None,
        errors: ErrorsConfig | None = None,
        id_column: str | None = None,
    ):
        """Initialize a Parquet data selection.

        Args:
            name: Name identifier for this selection.
            path: Path to the Parquet file or directory.
            batch_size: Number of rows per batch (default: the loader ``batch_size`` default).
            threads: Number of threads for parallel reading (default: 4).
            filters_dict: Optional dictionary of column filters to apply.
            filesystem: Optional PyArrow filesystem for reading.
            decoders: Columns holding bytes or file paths, keyed by column.
            transforms: List of transform configs (column cast operations).
            storage_config: Optional storage configuration for bucket resolution.
            errors: Policies for image read failures.
            id_column: Row identifier column, always read and checked for nulls.
        """
        self.name = name
        self.path = path
        self.errors = errors
        self.id_column = id_column
        self.batch_size = batch_size
        self.threads = threads
        self.filters_dict = filters_dict
        self.filesystem = filesystem
        self.storage_config = storage_config
        self.decoders: dict[str, dict[str, Any]] = {d["column"]: d for d in decoders or []}
        self.transforms = transforms or []
        self.columns_list: list[str] | None = None
        self.dataset: pq.ParquetDataset | None = None
        self.samples_count: int = 0

    def _build_filter_expr(self) -> Any:
        """Build a PyArrow filter expression from the filters dictionary.

        Converts the filters_dict configuration into a combined pyarrow
        compute expression using AND logic across all filter conditions.

        Returns:
            PyArrow compute expression for filtering, or None if no filters.
        """
        if self.filters_dict is None:
            return None
        expr = None
        for col, val in self.filters_dict.items():
            # None reads every column: the filter column is already in.
            if self.columns_list is not None and col not in self.columns_list:
                self.columns_list.append(col)
            from dqm_ml_job.dataloaders.filters import build_filter_condition

            col_expr = build_filter_condition(
                col,
                val,
                wildcard_fn=lambda c, vals: _match_wildcard_arrow(pc.field(c), vals),
                isin_fn=lambda c, vals: pc.is_in(pc.field(c), pa.array(vals)),
                equal_fn=lambda c, v: pc.equal(pc.field(c), v),
            )
            expr = col_expr if expr is None else (expr & col_expr)
        return expr

    @override
    def bootstrap(self, columns_list: list[str]) -> None:
        """Initialize the parquet dataset and filter expression.

        Args:
            columns_list: Names of columns to load from the parquet file.
                Empty list means read all columns.
        """
        self.columns_list = columns_list or None
        if self.columns_list is not None and self.id_column and self.id_column not in self.columns_list:
            self.columns_list = [self.id_column, *self.columns_list]
        logger.debug(f"[DEBUG] ParquetDataSelection.bootstrap: {self.name} received columns_list = {columns_list}")
        self.filter_expr = self._build_filter_expr()
        logger.debug(f"[DEBUG] ParquetDataSelection.bootstrap: filter_expr = {self.filter_expr}")
        self.dataset = pq.ParquetDataset(self.path, filters=self.filter_expr, filesystem=self.filesystem)
        if len(self.dataset.fragments) > 0:
            self.samples_count = sum(p.count_rows() for p in self.dataset.fragments)
        else:
            self.samples_count = 0

    def __len__(self) -> int:
        """Return the number of samples in this selection.

        Returns:
            int: Number of samples in the data.
        """
        return int(self.samples_count)

    @override
    def get_nb_batches(self) -> int:
        """Return the estimated number of batches in this selection.

        Returns:
            Number of batches based on total samples and batch size.
        """
        return int(len(self) / self.batch_size) + (len(self) % self.batch_size > 0)

    @override
    def __iter__(self) -> Any:
        """Iterate over the selection, yielding pyarrow RecordBatch objects.

        Yields:
            pyarrow.RecordBatch: Batches of data from the Parquet file.
        """
        if self.dataset is None:
            return
        logger.debug(f"[DEBUG] ParquetDataSelection.__iter__: {self.name} using columns_list = {self.columns_list}")
        index = 0
        for file in self.dataset.files:
            parquet_file = pq.ParquetFile(file, filesystem=self.filesystem)
            batch_iterator = parquet_file.iter_batches(
                batch_size=self.batch_size,
                columns=self.columns_list,
                use_threads=self.threads,
            )
            for batch in batch_iterator:
                if self.filter_expr is not None:
                    batch = batch.filter(self.filter_expr)
                if len(batch) == 0:
                    continue
                index += 1
                check_no_null_id(self.name, self.id_column, batch, index)
                batch = self._apply_transforms(batch)
                batch = self._read_path_columns(batch)
                logger.debug(
                    "[DEBUG] ParquetDataSelection.__iter__: %s yielded batch with columns = %s",
                    self.name,
                    batch.schema.names,
                )
                yield batch

    def _apply_transforms(self, batch: pa.RecordBatch) -> pa.RecordBatch:
        """Apply column transforms (cast operations) to the batch.

        For each transform entry:
        - If ``in_place``, overwrite the column in-place.
        - Otherwise, append a new column named ``<column>_<to_type>``.
        """
        for t in self.transforms:
            col_idx = batch.schema.get_field_index(t["column"])
            if col_idx == -1:
                continue
            target_type = _resolve_pyarrow_type(t["to_type"])
            cast_col = batch.column(col_idx).cast(target_type)
            if t.get("in_place", False):
                batch = batch.set_column(col_idx, t["column"], cast_col)
            else:
                new_name = f"{t['column']}_{t['to_type']}"
                batch = batch.append_column(pa.field(new_name, target_type), cast_col)
        return batch

    def _read_path_columns(self, batch: pa.RecordBatch) -> pa.RecordBatch:
        """Read the file paths of the decoder columns into raw bytes.

        Args:
            batch: Input record batch.

        Returns:
            A record batch with the decoder columns converted to bytes.
        """
        return read_path_columns(
            batch,
            list(self.decoders.values()),
            self._read_image_bytes,
            label=self.name,
            errors=self.errors,
        )

    def _read_image_bytes(self, path: str) -> bytes:
        """Read one image path from the configured filesystem.

        Args:
            path: File path, with the decoder's ``prefix`` already prepended.

        Returns:
            Raw image bytes.
        """
        if self.filesystem is None:
            return Path(path).read_bytes()
        full_path = resolve_bucket_path(self.filesystem, path, self.storage_config)
        with self.filesystem.open_input_stream(full_path) as handle:
            return bytes(handle.read())


class ParquetDataLoader:
    """Data loader for Parquet files that generates one or more DataSelections.

    This loader can read from a single Parquet file or a directory of Parquet
    files, optionally splitting the data by a column value to create multiple
    selections.

    Attributes:
        type: The loader type identifier ("parquet").
        filesystem: Optional PyArrow filesystem for reading.
    """

    type: str = "parquet"

    def __init__(self, name: str, config: dict[str, Any] | None = None):
        """Initialize the Parquet data loader.

        Args:
            name: Unique name for this loader instance.
            config: Configuration dictionary containing:
                - path: Path to Parquet file or directory (required)
                - batch_size: Rows per batch (default: the loader ``batch_size`` default)
                - threads: Number of threads (default: 4)
                - split_by: Column name to split selections by
                - split_values: Specific values to split on
                - filter.: list of filters
                - storage: Storage configuration (bool or dict)

        Raises:
            ValueError: If required config keys are missing.
        """
        if config is None:
            config = {}
        self.name = name
        self.config = config
        self.path: str = config["path"]
        self.batch_size = config.get("batch_size", DEFAULT_BATCH_SIZE)
        self.threads = config.get("threads", 4)
        # Use SplitConfig model fields instead of hardcoded keys
        from dqm_ml_core.models.dataloaders import SplitConfig

        split = config.get("split")
        self.split = SplitConfig.model_validate(split) if split else None
        filters = config.get("filters")
        # transform the list of dict into a dict
        self.filters_dict = {}
        if filters is not None:
            for item in filters:
                column = item["column"]
                self.filters_dict[column] = item["values"]
        logger.debug(f"[DEBUG] ParquetDataLoader.__init__: filters_dict = {self.filters_dict}")

        self.id_column = config.get("id_column")
        self.decoders = config.get("decoders") or []
        self.transforms = config.get("transform", [])
        self.errors = loader_errors(config)
        self.data_columns: list[str] | None = None  # the batch columns, set by get_selections

        files = LoaderFiles(config.get("storage"))
        self.filesystem = files.filesystem
        self.storage_config = files.storage_config

    def _resolve_selection_path(self) -> str:
        """Resolve the full path, prepending S3 bucket if applicable."""
        return resolve_bucket_path(self.filesystem, self.path, self.storage_config)

    def _read_split_values(self, column: str) -> list[Any]:
        """Read the unique values of a column from the Parquet dataset."""
        path = self._resolve_selection_path()
        table = pq.read_table(path, columns=[column], filesystem=self.filesystem)
        return list(pc.unique(table.column(0)).to_pylist())

    def _make_selection(self, name: str, path: str, filters_dict: dict[str, Any]) -> ParquetDataSelection:
        """Create a ParquetDataSelection for the given name and filters."""
        return ParquetDataSelection(
            name=name,
            path=path,
            batch_size=self.batch_size,
            threads=self.threads,
            filters_dict=filters_dict,
            filesystem=self.filesystem,
            decoders=self.decoders,
            transforms=self.transforms,
            storage_config=self.storage_config,
            errors=self.errors,
            id_column=self.id_column,
        )

    def _check_decoder_columns(self, dataset: pq.ParquetDataset) -> None:
        """Fail when a file of the dataset lacks a decoder column.

        Each file's schema is read (metadata only), so a column missing from
        one file of several is caught before any row is read.
        """
        if not self.decoders:
            return
        for file in dataset.files:
            columns = pq.read_schema(file, filesystem=self.filesystem).names
            check_decoder_columns_exist(self.name, self.decoders, columns, file)

    def get_selections(self) -> list[DataSelection]:
        """Create one or more ParquetDataSelection instances based on configuration.

        Returns:
            A list of DataSelection instances. If split_by is configured,
            returns one selection per unique value. Otherwise, returns a
            single selection for the entire dataset.
        """
        path = self._resolve_selection_path()
        try:
            dataset = pq.ParquetDataset(path, filesystem=self.filesystem)
        except FileNotFoundError as exc:
            on_missing_data_file(self.errors, self.name, self.path, exc)
            self.data_columns = []
            return []
        self.data_columns = batch_columns(dataset.schema.names, self.transforms)
        check_id_column_exists(self.name, self.id_column, dataset.schema.names)
        self._check_decoder_columns(dataset)
        split = self.split
        if split is None:
            return [self._make_selection(self.name, path, self.filters_dict)]

        values = resolve_split_values(split, path, self._read_split_values)

        return [
            self._make_selection(
                f"{self.name}_{val}",
                path,
                {**(self.filters_dict or {}), split.by: val},
            )
            for val in values
        ]
