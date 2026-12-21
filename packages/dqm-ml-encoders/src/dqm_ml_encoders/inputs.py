"""Input columns of the encoders.

``pca`` and ``tsne`` read either several scalar numeric columns, stacked in
the order of ``columns.input``, or Embedding columns (lists of numbers,
fixed-size or not, each of one length on every row), concatenated in the
order of ``columns.input``: all the values of the first column, then of the
next. On a time Series loader, the channels of a Sample are such columns,
so the concatenation is channel-major. :func:`stack_inputs` is the single
path from those columns to the (N, D) float64 matrix the encoders compute
on. A null, NaN or infinite value stops the job: the encoders never impute
a value. The text encoders read one string column through
:func:`input_texts`.
"""

from collections.abc import Sequence
from typing import Any

from dqm_ml_core.utils.text import to_texts
import numpy as np
import pyarrow as pa

FILL_HINT = "fill or filter the data before dqm-ml"
"""Advice given with every null, NaN or infinite value."""


def _is_number(data_type: pa.DataType) -> bool:
    """Return True for integer and floating Arrow types (not booleans or decimals)."""
    return bool(pa.types.is_integer(data_type) or pa.types.is_floating(data_type))


def _is_vector(data_type: pa.DataType) -> bool:
    """Return True for a fixed-size list of numbers (an Embedding column)."""
    return bool(pa.types.is_fixed_size_list(data_type) and _is_number(data_type.value_type))


def _is_number_list(data_type: pa.DataType) -> bool:
    """Return True for a variable-size list of numbers (a whole Series channel, for example)."""
    return bool((pa.types.is_list(data_type) or pa.types.is_large_list(data_type)) and _is_number(data_type.value_type))


LENGTH_HINT = (
    "the input needs one width: on time Series, time-normalise every Series to the same number of points "
    "before dqm-ml, or read them with sample: window"
)
"""Advice given when the lists of an input column differ in length."""


def _bad_rows(owner: str, column: str, values: np.ndarray, nulls: np.ndarray) -> None:
    """Raise when a row holds a null, NaN or infinite value, naming the first row and the count."""
    finite = np.isfinite(values).reshape(values.shape[0], -1).all(axis=1)
    bad = nulls | ~finite
    if not bad.any():
        return
    first = int(np.argmax(bad))
    row_values = values[first].reshape(-1)
    if nulls[first]:
        kind = "a null"
    elif np.isnan(row_values).any():
        kind = "NaN"
    else:
        kind = "an infinite value"
    raise ValueError(
        f"[{owner}] column '{column}' has {int(bad.sum())} row(s) with a null, NaN or infinite value "
        f"(first at row {first} of the batch: {kind}); {FILL_HINT}"
    )


def _vector_matrix(owner: str, column: str, array: pa.FixedSizeListArray) -> np.ndarray:
    """Return an Embedding column as an (N, D) float64 matrix; check nulls, NaN and infinities."""
    width = array.type.list_size
    # The child values of the rows of this slice, null rows included (flatten() would drop them).
    child = array.values.slice(array.offset * width, len(array) * width)
    nulls = np.asarray(array.is_null().to_numpy(zero_copy_only=False), dtype=bool)
    if child.null_count:
        value_nulls = np.asarray(child.is_null().to_numpy(zero_copy_only=False), dtype=bool)
        nulls = nulls | value_nulls.reshape(len(array), width).any(axis=1)
    values = np.asarray(child.fill_null(0).to_numpy(zero_copy_only=False), dtype=np.float64).reshape(len(array), width)
    _bad_rows(owner, column, values, nulls)
    return values


def _name(names: Sequence[Any] | pa.Array, row: int) -> Any:
    """The name of a row, from a list or an Arrow array."""
    value = names[row]
    return value.as_py() if isinstance(value, pa.Scalar) else value


def _list_matrix(owner: str, column: str, array: pa.Array, names: Sequence[Any] | pa.Array | None) -> np.ndarray:
    """Return a variable-size list column as an (N, D) float64 matrix; every row must hold D values."""
    nulls = np.asarray(array.is_null().to_numpy(zero_copy_only=False), dtype=bool)
    _bad_rows(owner, column, np.zeros((len(array), 1)), nulls)
    lengths = np.asarray(array.value_lengths().to_numpy(zero_copy_only=False), dtype=np.int64)
    if lengths.size == 0:
        return np.empty((0, 0), dtype=np.float64)
    other = np.nonzero(lengths != lengths[0])[0]
    if other.size:
        row = int(other[0])
        if names is not None:
            first, second, where = f"'{_name(names, 0)}'", f"'{_name(names, row)}'", ""
        else:
            first, second, where = "row 0", f"row {row}", " (rows counted within the batch)"
        raise ValueError(
            f"[{owner}] column '{column}' holds lists of different lengths: {first} has {int(lengths[0])} "
            f"values, {second} has {int(lengths[row])}{where}; {LENGTH_HINT}"
        )
    width = int(lengths[0])
    # flatten() gives the values of the rows of this slice only, in row order.
    child = array.flatten()
    value_nulls = np.asarray(child.is_null().to_numpy(zero_copy_only=False), dtype=bool).reshape(len(array), width)
    values = np.asarray(child.fill_null(0).to_numpy(zero_copy_only=False), dtype=np.float64).reshape(len(array), width)
    _bad_rows(owner, column, values, np.asarray(value_nulls.any(axis=1), dtype=bool))
    return values


def _scalar_matrix(owner: str, column: str, array: pa.Array) -> np.ndarray:
    """Return a scalar numeric column as an (N, 1) float64 matrix; check nulls, NaN and infinities."""
    nulls = np.asarray(array.is_null().to_numpy(zero_copy_only=False), dtype=bool)
    values = np.asarray(array.fill_null(0).to_numpy(zero_copy_only=False), dtype=np.float64).reshape(-1, 1)
    _bad_rows(owner, column, values, nulls)
    return values


def stack_inputs(
    arrays: list[tuple[str, pa.Array]], owner: str, names: Sequence[Any] | pa.Array | None = None
) -> np.ndarray:
    """Stack the input columns of an encoder into one float64 matrix.

    The inputs are either scalar numeric columns (width 1 each), stacked in
    the given order, or Embedding columns: lists of numbers, fixed-size
    (width: the list size) or not (width: the length of the lists, which
    must be the same on every row), concatenated in the given order, all
    the values of the first column, then of the next. The width is the sum.

    Args:
        arrays: ``(column name, array)`` pairs, in ``columns.input`` order.
        owner: Processor name, for messages.
        names: A name per row (the Series id of each Sample, for example),
            used in the message on lists of different lengths.

    Returns:
        A new (N, D) float64 matrix.

    Raises:
        ValueError: If a column is not numeric, scalar and Embedding columns
            are mixed, the lists of a column differ in length, or a row holds
            a null, NaN or infinite value; the message names the column (and
            the first row and the count).
    """
    parts: list[np.ndarray] = []
    kinds: dict[bool, str] = {}
    for column, array in arrays:
        if isinstance(array, pa.ChunkedArray):
            array = array.combine_chunks()
        is_list = _is_vector(array.type) or _is_number_list(array.type)
        if not is_list and not _is_number(array.type):
            raise ValueError(
                f"[{owner}] column '{column}' has Arrow type {array.type}; expected a numeric column "
                "(integer or float) or an Embedding column (a list of numbers)"
            )
        kinds.setdefault(is_list, column)
        if len(kinds) > 1:
            embedding, scalar = kinds[True], kinds[False]
            raise ValueError(
                f"[{owner}] column '{embedding}' is an Embedding and column '{scalar}' a scalar column; the inputs "
                "are either scalar numeric columns or Embedding columns, not both"
            )
        if _is_vector(array.type):
            parts.append(_vector_matrix(owner, column, array))
        elif is_list:
            parts.append(_list_matrix(owner, column, array, names))
        else:
            parts.append(_scalar_matrix(owner, column, array))
    return np.hstack(parts) if parts else np.empty((0, 0), dtype=np.float64)


def resolve_columns(processor: Any, batch: pa.RecordBatch, prev_features: dict[str, pa.Array]) -> list[str]:
    """Return the encoder's input columns, in ``columns.input`` order, after checking they exist.

    The names are literal (the configuration rejects wildcards), so this
    only checks, on the batch it is given, that each one is in the batch or
    among the features computed before.

    Args:
        processor: The encoder (its ``name`` and ``input_columns`` are read).
        batch: The input batch.
        prev_features: Features already computed by preceding processors.

    Returns:
        The column names.

    Raises:
        ValueError: If a column is in neither.
    """
    columns = list(processor.input_columns)
    for column in columns:
        if column not in prev_features and column not in batch.schema.names:
            raise ValueError(f"[{processor.name}] column '{column}' not found in the batch or the generated features")
    return columns


def input_arrays(
    columns: list[str], batch: pa.RecordBatch, prev_features: dict[str, pa.Array]
) -> list[tuple[str, pa.Array]]:
    """Return ``(name, array)`` for each column, generated features first, then the batch."""
    return [(column, prev_features[column] if column in prev_features else batch.column(column)) for column in columns]


def input_texts(processor: Any, batch: pa.RecordBatch, prev_features: dict[str, pa.Array], kind: str) -> list[str]:
    """Return the texts of a text encoder's one input column.

    Args:
        processor: The encoder (its ``name`` and ``input_columns`` are read).
        batch: The input batch.
        prev_features: Features already computed by preceding processors.
        kind: The encoder type, for messages.

    Returns:
        One string per row.

    Raises:
        ValueError: If the column is missing, not a string column, or holds a null.
    """
    columns = resolve_columns(processor, batch, prev_features)
    if len(columns) != 1:
        raise ValueError(f"[{processor.name}] a {kind} encoder takes exactly one text column, got {columns}")
    ((column, array),) = input_arrays(columns, batch, prev_features)
    try:
        return to_texts(array, column)
    except TypeError as exc:
        raise ValueError(f"[{processor.name}] {exc}; {kind} needs a string column") from exc
    except ValueError as exc:
        raise ValueError(f"[{processor.name}] {exc} (row counted within the batch)") from exc
