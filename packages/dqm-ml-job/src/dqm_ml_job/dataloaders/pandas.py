"""Pandas data loader for reading CSV files.

This module contains the PandasDataLoader and PandasDataSelection classes
for loading and iterating over CSV file data using Pandas. The file is
read in chunks of ``batch_size`` rows, through the loader's storage
filesystem when one is set.
"""

from collections.abc import Iterator
import fnmatch
import logging
from typing import Any

from dqm_ml_core.models.dataloaders import DataLoaderConfig
from dqm_ml_core.models.global_ import ErrorsConfig
import pandas as pd
import pyarrow as pa

# COMPATIBILITY : from typing import Any, override # When support of 3.11 will be removed
from typing_extensions import override

from dqm_ml_job.dataloaders.columns import batch_columns
from dqm_ml_job.dataloaders.files import LoaderFiles
from dqm_ml_job.dataloaders.id_column import check_id_column_exists, check_no_null_id
from dqm_ml_job.dataloaders.image_columns import check_decoder_columns_exist, read_path_columns
from dqm_ml_job.dataloaders.proto import DataSelection
from dqm_ml_job.dataloaders.read_errors import loader_errors, on_missing_data_file
from dqm_ml_job.dataloaders.split import resolve_split_values

logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE: int = DataLoaderConfig.model_fields["batch_size"].default
"""Rows per batch when the configuration does not set ``batch_size``."""


def _match_wildcard(series: pd.Series, patterns: list[str]) -> pd.Series:
    """Return boolean mask for rows matching any wildcard pattern.

    Args:
        series: Pandas Series to filter.
        patterns: List of patterns with fnmatch wildcards (* and ?).

    Returns:
        Boolean Series indicating matches.
    """
    mask = pd.Series(False, index=series.index)
    for pattern in patterns:
        mask = mask | series.astype(str).apply(lambda x, p=pattern: fnmatch.fnmatch(x, p))
    return mask


_PANDAS_TYPE_MAP: dict[str, Any] = {
    "int32": "int32",
    "int64": "int64",
    "float32": "float32",
    "float64": "float64",
    "bool": "bool",
    "str": "string",
    "categorical": "category",
}


def _to_pyarrow_array(series: pd.Series) -> pa.Array:
    """Convert a pandas Series to a single, flat PyArrow array.

    ``pa.array`` returns a ``ChunkedArray`` for pandas 3 Arrow-backed string
    columns that span multiple chunks. ``RecordBatch.from_arrays`` only accepts
    flat arrays, so combine the chunks first.

    Args:
        series: Pandas Series to convert.

    Returns:
        A flat PyArrow array holding the values of the series.
    """
    array = pa.array(series)
    if isinstance(array, pa.ChunkedArray):
        if not array.chunks:
            return pa.array([], type=array.type)
        return pa.concat_arrays(array.chunks)
    return array


def _unified_dtype(dtypes: set[Any]) -> Any:
    """The dtype a whole-file read gives a column read as chunks of ``dtypes``.

    Integers and floats mix into floats (a chunk with a missing value reads
    as floats); any other mix reads as strings.
    """
    if len(dtypes) == 1:
        return next(iter(dtypes))
    if all(pd.api.types.is_numeric_dtype(d) and not pd.api.types.is_bool_dtype(d) for d in dtypes):
        return "float64"
    return "str"


def _apply_pandas_transforms(df: pd.DataFrame, transforms: list[dict[str, Any]]) -> None:
    """Apply column transforms to a pandas DataFrame in-place."""
    for t in transforms:
        col = t["column"]
        if col not in df.columns:
            continue
        pandas_type = _PANDAS_TYPE_MAP[t["to_type"]]
        if t.get("in_place", False):
            df[col] = df[col].astype(pandas_type)
        else:
            new_name = f"{col}_{t['to_type']}"
            df[new_name] = df[col].astype(pandas_type)


class PandasDataSelection(DataSelection):
    """A selection of data from a CSV file loaded via Pandas.

    This class represents data loaded from a CSV file and provides
    an iterator over PyArrow RecordBatches.

    Attributes:
        name: Name identifier for this selection.
        path: Path to the CSV file.
        batch_size: Rows per yielded batch.
        dtypes: Column dtypes fixed for every chunk (set by ``bootstrap``).
        num_rows: Rows left after the filters (set by ``bootstrap``).
        decoders: Columns holding bytes or file paths, keyed by column.
        transforms: List of transform configs (column cast operations).
    """

    def __init__(
        self,
        name: str,
        path: str,
        decoders: list[dict[str, Any]] | None = None,
        transforms: list[dict[str, Any]] | None = None,
        filters_dict: dict[str, Any] | None = None,
        errors: ErrorsConfig | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        files: LoaderFiles | None = None,
        id_column: str | None = None,
    ):
        """Initialize a Pandas data selection.

        Args:
            name: Name identifier for this selection.
            path: Path to the CSV file.
            decoders: Columns holding bytes or file paths, keyed by column.
            transforms: List of transform configs (column cast operations).
            filters_dict: Column-value pairs to filter rows by.
            errors: Policies for image read failures.
            batch_size: Rows per yielded batch.
            files: File access of the loader (local files when None).
            id_column: Row identifier column, checked for nulls.
        """
        self.id_column = id_column
        self.name = name
        self.path = path
        self.errors = errors
        self.batch_size = batch_size
        self.files = files or LoaderFiles(None)
        self.decoders: dict[str, dict[str, Any]] = {d["column"]: d for d in decoders or []}
        self.transforms = transforms or []
        self.filters_dict = filters_dict or {}
        self.dtypes: dict[str, Any] | None = None
        self.num_rows = 0

    def _chunks(self, dtypes: dict[str, Any] | None = None) -> Iterator[pd.DataFrame]:
        """The filtered chunks of the file, ``batch_size`` rows read at a time."""
        with self.files.open(self.path) as handle:
            for chunk in pd.read_csv(handle, sep=",", chunksize=self.batch_size, dtype=dtypes):
                yield self._filter(chunk)

    def _filter(self, chunk: pd.DataFrame) -> pd.DataFrame:
        from dqm_ml_job.dataloaders.filters import build_filter_condition

        data = chunk
        for col, val in self.filters_dict.items():
            condition = build_filter_condition(
                col,
                val,
                wildcard_fn=lambda c, vals: _match_wildcard(chunk[c], vals),
                isin_fn=lambda c, vals: chunk[c].isin(vals),
                equal_fn=lambda c, v: chunk[c] == v,
            )
            data = data[condition.reindex(data.index, fill_value=False)]
        return data

    @override
    def bootstrap(self, columns_list: list[str] | None = None) -> None:
        """Read the file once to fix the column dtypes and count the rows kept.

        Every chunk is then read with the dtypes a whole-file read gives, so
        a column keeps the same type in every batch.

        Args:
            columns_list: Unused, kept for API compatibility.
        """
        seen: dict[str, set[Any]] = {}
        self.num_rows = 0
        for chunk in self._chunks():
            self.num_rows += len(chunk)
            for column, dtype in chunk.dtypes.items():
                seen.setdefault(str(column), set()).add(dtype)
        self.dtypes = {column: _unified_dtype(dtypes) for column, dtypes in seen.items()}

    def __len__(self) -> int:
        """Return the number of samples in this selection.

        Returns:
            int: Number of rows left after the filters.
        """
        return self.num_rows

    @override
    def get_nb_batches(self) -> int:
        """Return the number of batches of ``batch_size`` rows.

        Returns:
            Number of batches the selection yields.
        """
        return -(-self.num_rows // self.batch_size)

    def _rows(self) -> Iterator[pd.DataFrame]:
        """Frames of exactly ``batch_size`` filtered rows, the last one shorter."""
        pending: list[pd.DataFrame] = []
        size = 0
        for chunk in self._chunks(self.dtypes):
            pending.append(chunk)
            size += len(chunk)
            while size >= self.batch_size:
                frame = pd.concat(pending)
                yield frame.iloc[: self.batch_size]
                rest = frame.iloc[self.batch_size :]
                pending, size = [rest], len(rest)
        if size:
            yield pd.concat(pending)

    @override
    def __iter__(self) -> Any:
        """Iterate over the selection, yielding pyarrow RecordBatch objects.

        Yields:
            pyarrow.RecordBatch: Batches of up to ``batch_size`` rows.
        """
        if self.dtypes is None:
            return
        for index, frame in enumerate(self._rows(), start=1):
            df = frame.copy() if self.transforms else frame
            _apply_pandas_transforms(df, self.transforms)
            batch = pa.RecordBatch.from_arrays(
                [_to_pyarrow_array(df[column]) for column in df.columns],
                names=[str(column) for column in df.columns],
            )
            check_no_null_id(self.name, self.id_column, batch, index)
            yield self._read_path_columns(batch)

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
            self.files.read_bytes,
            label=self.name,
            errors=self.errors,
        )

    @override
    def __repr__(self) -> str:
        """Return a string representation of this PandasDataSelection.

        Returns:
            str: String representation of the selection.
        """
        return f"PandasSelection(name='{self.name}', path='{self.path}')"


class PandasDataLoader:
    """Data loader for CSV files using Pandas.

    This loader reads CSV files and provides DataSelections for
    processing by the DQM pipeline.

    Attributes:
        type: The loader type identifier ("csv").
    """

    type: str = "csv"

    def __init__(self, name: str, config: dict[str, Any] | None = None):
        """Initialize the Pandas data loader.

        Args:
            name: Unique name for this loader instance.
            config: Configuration dictionary containing:
                - path: Path to CSV file (required)
                - batch_size: Rows per batch (default: the loader ``batch_size`` default)
                - storage: Storage the CSV file and its images are read from

        Raises:
            ValueError: If required config keys are missing.
        """
        if config is None:
            config = {}
        self.name = name
        self.path = config["path"]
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
        self.id_column = config.get("id_column")
        self.decoders = config.get("decoders") or []
        self.transforms = config.get("transform", [])
        self.errors = loader_errors(config)
        self.batch_size = config.get("batch_size") or DEFAULT_BATCH_SIZE
        self.files = LoaderFiles(config.get("storage"))
        self.data_columns: list[str] | None = None  # the batch columns, set by get_selections

    def _read_split_values(self, column: str) -> list[Any]:
        """Read the unique values of a column from the CSV file."""
        values: dict[Any, None] = {}
        with self.files.open(self.path) as handle:
            for chunk in pd.read_csv(handle, sep=",", usecols=[column], chunksize=self.batch_size):
                values.update(dict.fromkeys(chunk[column].unique()))
        return list(values)

    def _make_selection(self, name: str, filters_dict: dict[str, Any]) -> PandasDataSelection:
        """Create a PandasDataSelection for the given name and filters."""
        return PandasDataSelection(
            name=name,
            path=self.path,
            decoders=self.decoders,
            transforms=self.transforms,
            filters_dict=filters_dict,
            errors=self.errors,
            batch_size=self.batch_size,
            files=self.files,
            id_column=self.id_column,
        )

    def get_selections(self) -> list[DataSelection]:
        """Create one or more PandasDataSelection instances based on split config.

        If split is configured, returns one selection per split value.
        Otherwise returns a single selection for the entire CSV file.

        Returns:
            A list of DataSelection instances.
        """
        if not self.files.exists(self.path):
            on_missing_data_file(self.errors, self.name, self.path, FileNotFoundError(self.path))
            self.data_columns = []
            return []
        with self.files.open(self.path) as handle:
            header = [str(c) for c in pd.read_csv(handle, sep=",", nrows=0).columns]
        self.data_columns = batch_columns(header, self.transforms)
        check_id_column_exists(self.name, self.id_column, header)
        check_decoder_columns_exist(self.name, self.decoders, header, self.path)
        split = self.split
        if split is None:
            return [self._make_selection(self.name, self.filters_dict)]

        values = resolve_split_values(split, self.path, self._read_split_values)

        return [
            self._make_selection(f"{self.name}_{val}", {**(self.filters_dict or {}), split.by: val}) for val in values
        ]
