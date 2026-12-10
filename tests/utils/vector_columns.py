"""Vector (Embedding) columns written straight into generated test data.

Tests that need an embedding column write it into the parquet they
generate: one ``fixed_size_list<float32>`` per row, stacked from numeric
columns in the given order.
"""

from collections.abc import Sequence

import numpy as np
import pyarrow as pa


def vector_array(columns: Sequence[object], normalize: str | None = None) -> pa.FixedSizeListArray:
    """Stack 1-D numeric columns into one float32 vector per row.

    Args:
        columns: Columns of equal length (numpy arrays, lists or Arrow arrays), in vector order.
        normalize: ``"l2"`` to scale each row to unit length; None keeps the values.

    Returns:
        A ``fixed_size_list<float32>`` array with one vector per row.
    """
    matrix = np.column_stack([np.asarray(column, dtype=np.float64) for column in columns])
    if normalize == "l2":
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix = matrix / np.where(norms == 0.0, 1.0, norms)
    flat = pa.array(matrix.astype(np.float32).ravel(), type=pa.float32())
    return pa.FixedSizeListArray.from_arrays(flat, matrix.shape[1])


def with_vector(table: pa.Table, columns: Sequence[str], name: str, normalize: str | None = None) -> pa.Table:
    """Append a vector column stacked from ``columns`` of ``table``.

    Args:
        table: Source table.
        columns: Numeric columns of ``table``, in vector order.
        name: Name of the appended column.
        normalize: ``"l2"`` to scale each row to unit length; None keeps the values.

    Returns:
        The table with the vector column appended.
    """
    vectors = vector_array([table.column(c).to_numpy() for c in columns], normalize)
    return table.append_column(name, vectors)
