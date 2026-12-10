"""Unit tests for the shared vector-column helper ``to_float64_matrix``.

Covers numeric value types converted to float64, a new array rather than
a view, slices honoured, null rows and null values rejected with a clear
error, and width-1 and empty columns.
"""

from dqm_ml_core.utils.vectors import to_float64_matrix
import numpy as np
import pyarrow as pa
import pytest


def _fixed(values: np.ndarray, width: int) -> pa.FixedSizeListArray:
    """Build a fixed-size list array from a flat numpy array."""
    return pa.FixedSizeListArray.from_arrays(pa.array(values), width)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int8, np.int64])
def test_numeric_types_become_float64(dtype: type) -> None:
    """Float and integer values give a float64 (N, D) matrix, same values."""
    flat = np.arange(12).astype(dtype)
    mat = to_float64_matrix(_fixed(flat, 3))
    assert mat.dtype == np.float64
    assert mat.shape == (4, 3)
    np.testing.assert_array_equal(mat, flat.astype(np.float64).reshape(4, 3))


def test_result_is_a_new_array() -> None:
    """Modifying the matrix leaves the Arrow buffer unchanged."""
    arr = _fixed(np.arange(6, dtype=np.float64), 2)
    mat = to_float64_matrix(arr)
    mat[:] = -1.0
    np.testing.assert_array_equal(arr.flatten().to_numpy(), np.arange(6, dtype=np.float64))


def test_slice_gives_the_rows_of_the_slice() -> None:
    """A sliced array (non-zero offset) gives only its own rows."""
    arr = _fixed(np.arange(12, dtype=np.float32), 3)
    mat = to_float64_matrix(arr.slice(1, 2))
    np.testing.assert_array_equal(mat, np.arange(3, 9, dtype=np.float64).reshape(2, 3))


def test_null_row_raises_naming_the_column() -> None:
    """A null row raises a ValueError naming the column."""
    arr = pa.array([[1.0, 2.0], None, [3.0, 4.0]], type=pa.list_(pa.float32(), 2))
    with pytest.raises(ValueError, match=r"'emb' holds 1 null row\(s\)"):
        to_float64_matrix(arr, "emb")


def test_first_row_null_raises_value_error() -> None:
    """A null first row gives the same ValueError, not a TypeError."""
    arr = pa.array([None, [1.0, 2.0]], type=pa.list_(pa.float32(), 2))
    with pytest.raises(ValueError, match="must not contain nulls"):
        to_float64_matrix(arr, "emb")


def test_null_value_raises() -> None:
    """A null value inside a row raises the same ValueError."""
    arr = _fixed(pa.array([1.0, None, 3.0, 4.0]), 2)
    with pytest.raises(ValueError, match=r"0 null row\(s\) and 1 null value\(s\)"):
        to_float64_matrix(arr, "emb")


def test_width_one_and_empty() -> None:
    """Width 1 gives an (N, 1) matrix; an empty column gives (0, D)."""
    mat = to_float64_matrix(_fixed(np.array([1.0, 2.0], dtype=np.float32), 1))
    assert mat.shape == (2, 1)
    empty = _fixed(np.array([], dtype=np.float32), 4)
    assert to_float64_matrix(empty).shape == (0, 4)


def test_rejects_non_vector_input() -> None:
    """A plain array or a list of strings raises a TypeError."""
    with pytest.raises(TypeError, match="fixed-size list"):
        to_float64_matrix(pa.array([1.0, 2.0]))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="numeric"):
        to_float64_matrix(pa.array([["a", "b"]], type=pa.list_(pa.string(), 2)))
