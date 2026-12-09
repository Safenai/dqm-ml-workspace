"""Text column helpers shared by processors that consume text.

:func:`to_texts` is the single path from a text column to Python strings:
``string`` and ``large_string`` columns are read, dictionary-encoded strings
are decoded, and a null is an error naming its row, since a missing text is
never imputed.
"""

import pyarrow as pa


def is_string_type(data_type: pa.DataType) -> bool:
    """Return True for ``string`` and ``large_string``."""
    return bool(pa.types.is_string(data_type) or pa.types.is_large_string(data_type))


def to_texts(array: pa.Array | pa.ChunkedArray, column: str, first_row: int = 0) -> list[str]:
    """Convert a text column to a list of Python strings.

    Args:
        array: The column.
        column: Column name, for messages.
        first_row: Row number of the array's first element, so that a null is
            reported at its position in the selection.

    Returns:
        One string per row, in order.

    Raises:
        TypeError: If the column is not a (possibly dictionary-encoded) string column.
        ValueError: If the column holds a null, naming its row.
    """
    if isinstance(array, pa.ChunkedArray):
        array = array.combine_chunks()
    if pa.types.is_dictionary(array.type) and is_string_type(array.type.value_type):
        array = array.cast(array.type.value_type)
    if not is_string_type(array.type):
        raise TypeError(f"column '{column}' has type {array.type}; expected a string column")
    if array.null_count:
        row = first_row + array.is_null().to_pylist().index(True)
        raise ValueError(
            f"column '{column}' holds a null text at row {row}; texts are never imputed: fill or filter them upstream"
        )
    return [str(text) for text in array.to_pylist()]
