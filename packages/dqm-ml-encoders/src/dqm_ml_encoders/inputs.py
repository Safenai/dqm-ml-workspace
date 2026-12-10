"""Input columns of the encoders.

``pca`` and ``tsne`` read either several scalar numeric columns, stacked in
the order of ``columns.input``, or one Embedding column (a fixed-size list
of numbers). :func:`stack_inputs` is the single path from those columns to
the (N, D) float64 matrix the encoders compute on. A null, NaN or infinite
value stops the job: the encoders never impute a value. The text encoders
read one string column through :func:`input_texts`.
"""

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


def _scalar_matrix(owner: str, column: str, array: pa.Array) -> np.ndarray:
    """Return a scalar numeric column as an (N, 1) float64 matrix; check nulls, NaN and infinities."""
    nulls = np.asarray(array.is_null().to_numpy(zero_copy_only=False), dtype=bool)
    values = np.asarray(array.fill_null(0).to_numpy(zero_copy_only=False), dtype=np.float64).reshape(-1, 1)
    _bad_rows(owner, column, values, nulls)
    return values


def stack_inputs(arrays: list[tuple[str, pa.Array]], owner: str) -> np.ndarray:
    """Stack the input columns of an encoder into one float64 matrix.

    One input may be an Embedding column (width D: its list size) or a
    scalar numeric column (width 1). Several inputs must all be scalar
    numeric columns; they are stacked in the given order (width: their
    number).

    Args:
        arrays: ``(column name, array)`` pairs, in ``columns.input`` order.
        owner: Processor name, for messages.

    Returns:
        A new (N, D) float64 matrix.

    Raises:
        ValueError: If a column is not numeric, an Embedding is among
            several inputs, or a row holds a null, NaN or infinite value;
            the message names the column (and the first row and the count).
    """
    parts: list[np.ndarray] = []
    for column, array in arrays:
        if isinstance(array, pa.ChunkedArray):
            array = array.combine_chunks()
        if _is_vector(array.type):
            if len(arrays) > 1:
                raise ValueError(
                    f"[{owner}] column '{column}' is an Embedding ({array.type}); an Embedding must be "
                    "the only input: with several inputs, each must be a scalar numeric column"
                )
            return _vector_matrix(owner, column, array)
        if not _is_number(array.type):
            raise ValueError(
                f"[{owner}] column '{column}' has Arrow type {array.type}; expected a numeric column "
                "(integer or float) or one Embedding column"
            )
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
