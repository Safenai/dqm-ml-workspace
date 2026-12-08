"""Build one metrics-table column from the values of a metric across selections.

Each selection contributes one cell. A value may be a scalar, a Python
list, a numpy array or a pyarrow array:

- a pyarrow array of a non-list type is one scalar per selection (a
  processor's 1-element result, e.g. the gap's ``count``);
- a pyarrow array of a list type, a Python list or a numpy array is one
  list cell. numpy arrays keep their dtype (float32 stays ``list<float>``,
  2-D arrays become ``list<list<…>>``, built from the numpy buffers);
  pyarrow list arrays keep their type when every selection has the same
  one;
- a selection without the metric gets a null cell.
"""

from typing import Any

import numpy as np
import pyarrow as pa

_INT32_MAX = 2**31 - 1


def _is_list_type(data_type: pa.DataType) -> bool:
    """Return True for any Arrow list type."""
    checks = (pa.types.is_list, pa.types.is_large_list, pa.types.is_fixed_size_list)
    return any(bool(check(data_type)) for check in checks)


def _to_python(value: Any) -> Any:
    """Return the Python cell of one value (scalar, list, or nested list)."""
    if isinstance(value, pa.Array):
        items = value.to_pylist()
        return items[0] if len(items) == 1 else items
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _uniform_arrow_lists(values: list[Any]) -> pa.Array | None:
    """Concatenate 1-row Arrow list arrays sharing one type; ``None`` if not applicable."""
    present = [v for v in values if v is not None]
    if not present or not all(isinstance(v, pa.Array) and len(v) == 1 for v in present):
        return None
    types = {v.type for v in present}
    if len(types) != 1:
        return None
    (data_type,) = types
    if not _is_list_type(data_type):
        return None
    return pa.concat_arrays([v if v is not None else pa.nulls(1, data_type) for v in values])


def _list_type(value_type: pa.DataType, ndim: int, total: int) -> pa.DataType:
    """Return the (nested) list type for ``ndim`` dimensions; large lists past the 32-bit offsets."""
    factory = pa.large_list if total > _INT32_MAX else pa.list_
    data_type = value_type
    for _ in range(ndim):
        data_type = factory(data_type)
    return data_type


def _uniform_numpy(values: list[Any]) -> pa.Array | None:
    """Build list cells from numpy arrays sharing dtype and rank; ``None`` if not applicable."""
    present = [v for v in values if v is not None]
    if not present or not all(isinstance(v, np.ndarray) and v.ndim in (1, 2) for v in present):
        return None
    if len({(v.dtype, v.ndim) for v in present}) != 1:
        return None
    try:
        value_type = pa.from_numpy_dtype(present[0].dtype)
    except (pa.ArrowNotImplementedError, NotImplementedError):
        return None
    total = sum(int(v.size) for v in present)
    data_type = _list_type(value_type, present[0].ndim, total)
    if len(present) < len(values):
        # A null cell: build through Python lists (list arrays with a null mask need a recent pyarrow).
        return pa.array([v.tolist() if v is not None else None for v in values], type=data_type)
    return _numpy_list_array(present, value_type, total > _INT32_MAX)


def _offsets(lengths: list[int], large: bool) -> pa.Array:
    """Return list offsets for the given lengths (int64 for large lists)."""
    dtype = np.int64 if large else np.int32
    return pa.array(np.concatenate([[0], np.cumsum(lengths, dtype=np.int64)]).astype(dtype))


def _numpy_list_array(arrays: list[np.ndarray], value_type: pa.DataType, large: bool) -> pa.Array:
    """Build list cells straight from numpy buffers (no Python round trip).

    Args:
        arrays: One 1-D or 2-D array per selection, same dtype and rank.
        value_type: Arrow type of the values.
        large: Use 64-bit offsets.

    Returns:
        ``list<value_type>`` (1-D) or ``list<list<value_type>>`` (2-D).
    """
    list_cls = pa.LargeListArray if large else pa.ListArray
    flat = pa.array(np.concatenate([a.reshape(-1) for a in arrays]), type=value_type)
    if arrays[0].ndim == 1:
        return list_cls.from_arrays(_offsets([a.shape[0] for a in arrays], large), flat)
    row_lengths = [a.shape[1] for a in arrays for _ in range(a.shape[0])]
    rows = list_cls.from_arrays(_offsets(row_lengths, large), flat)
    return list_cls.from_arrays(_offsets([a.shape[0] for a in arrays], large), rows)


def build_metric_column(values: list[Any]) -> pa.Array:
    """Build the column of one metric, one cell per selection.

    Args:
        values: The metric's value in each selection, ``None`` where the
            selection has no such metric.

    Returns:
        A pyarrow array with one element per selection.
    """
    column = _uniform_arrow_lists(values)
    if column is None:
        column = _uniform_numpy(values)
    if column is None:
        column = pa.array([_to_python(v) for v in values])
    return column
