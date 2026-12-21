"""The Series helpers turn the channel columns of Sample batches into numpy arrays."""

from dqm_ml_core.utils.series import series_slices, to_series, to_windows
import numpy as np
import pyarrow as pa
import pytest


def _windows(values: np.ndarray) -> pa.FixedSizeListArray:
    """Windows ``(n, W)`` as a ``FixedSizeList`` column."""
    return pa.FixedSizeListArray.from_arrays(pa.array(values.reshape(-1)), values.shape[1])


def _whole(series: list[list[float]]) -> pa.LargeListArray:
    """Whole Series as a ``LargeList`` column."""
    return pa.array(series, pa.large_list(pa.float64()))


def test_to_windows_stacks_channels() -> None:
    """Windows of two channels give ``(n, W, C)``, channels in the order asked."""
    x = np.arange(12, dtype=np.float64).reshape(3, 4)
    batch = pa.RecordBatch.from_pydict({"sid": ["a", "a", "b"], "x": _windows(x), "y": _windows(-x)})

    array = to_windows(batch, ["y", "x"])

    assert array.shape == (3, 4, 2)
    np.testing.assert_array_equal(array[..., 0], -x)
    np.testing.assert_array_equal(array[..., 1], x)


def test_to_windows_on_a_slice_and_generated_columns() -> None:
    """A sliced column and a features mapping read the right Samples."""
    x = np.arange(12, dtype=np.float64).reshape(3, 4)

    array = to_windows({"x": _windows(x).slice(1, 2)}, ["x"])

    np.testing.assert_array_equal(array[..., 0], x[1:])


def test_to_windows_on_whole_series_of_one_length() -> None:
    """Whole Series of one length give one array."""
    array = to_windows({"x": _whole([[1.0, 2.0], [3.0, 4.0]])}, ["x"])

    np.testing.assert_array_equal(array[..., 0], [[1.0, 2.0], [3.0, 4.0]])


def test_to_windows_refuses_varied_lengths() -> None:
    """Samples of different lengths stop, naming two Series and their lengths."""
    batch = pa.RecordBatch.from_pydict({"sid": ["a", "b"], "x": _whole([[1.0, 2.0], [3.0, 4.0, 5.0]])})

    with pytest.raises(ValueError, match="series 'a' has 2 steps, series 'b' has 3"):
        to_windows(batch, ["x"], id_column="sid")


def test_to_series_values_and_offsets() -> None:
    """Whole Series of any length: values one after the other, and the offset of each Sample."""
    x = _whole([[1.0, 2.0], [3.0, 4.0, 5.0], [6.0]])
    y = _whole([[10.0, 20.0], [30.0, 40.0, 50.0], [60.0]])

    values, offsets = to_series({"x": x, "y": y}, ["x", "y"])

    assert offsets.tolist() == [0, 2, 5, 6]
    np.testing.assert_array_equal(values[:, 0], [1, 2, 3, 4, 5, 6])
    np.testing.assert_array_equal(values[2:5, 1], [30, 40, 50])


def test_to_series_refuses_a_scalar_column() -> None:
    """A column that is not a list holds no Series values."""
    with pytest.raises(TypeError, match="channel 'x' is not a list column"):
        to_series({"x": pa.array([1.0, 2.0])}, ["x"])


def test_series_slices() -> None:
    """One slice per run of one id."""
    assert series_slices(pa.array(["a", "a", "b", "c", "c", "c"])) == [slice(0, 2), slice(2, 3), slice(3, 6)]
    assert series_slices(pa.array([7])) == [slice(0, 1)]
    assert series_slices(pa.array([], pa.string())) == []
