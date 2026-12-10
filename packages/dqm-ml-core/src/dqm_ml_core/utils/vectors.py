"""Vector column helpers shared by processors that consume embeddings.

Embeddings travel as ``FixedSizeList<float32>`` columns; every computation
on them runs in float64. :func:`to_float64_matrix` is the single path from
such a column to a numpy matrix, so the conversion happens once, before any
sum, product or decomposition.
"""

import numpy as np
import pyarrow as pa


def to_float64_matrix(arr: pa.FixedSizeListArray, column: str | None = None) -> np.ndarray:
    """Convert a fixed-size numeric list column to an (N, D) float64 matrix.

    The result is always a new array (never a view of the Arrow buffers), so
    callers may modify it. Slices are honoured: only the rows of the slice
    are returned. The width comes from the list type, so empty columns give
    a (0, D) matrix.

    Args:
        arr: Fixed-size list array whose values are floating or integer.
        column: Column name, used in error messages only.

    Returns:
        A float64 array of shape (len(arr), list_size).

    Raises:
        TypeError: If ``arr`` is not a fixed-size list of a numeric type.
        ValueError: If ``arr`` holds null rows or null values.
    """
    name = f"'{column}'" if column else "vector column"
    if not pa.types.is_fixed_size_list(arr.type):
        raise TypeError(f"{name}: expected a fixed-size list column, found Arrow type {arr.type}")
    value_type = arr.type.value_type
    if not (pa.types.is_floating(value_type) or pa.types.is_integer(value_type)):
        raise TypeError(f"{name}: expected numeric vector values, found Arrow type {arr.type}")

    width = arr.type.list_size
    # flatten() honours the slice offset but drops null rows, so check rows first.
    flat = arr.flatten()
    null_rows = arr.null_count
    null_values = flat.null_count
    if null_rows or null_values:
        raise ValueError(
            f"{name} holds {null_rows} null row(s) and {null_values} null value(s); "
            f"vector columns must not contain nulls."
        )
    values = np.array(flat.to_numpy(zero_copy_only=False), dtype=np.float64, copy=True)
    return values.reshape(len(arr), width)
