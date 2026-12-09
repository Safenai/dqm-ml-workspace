"""Stacking of the ``pca`` and ``tsne`` encoder inputs into one float64 matrix."""

from types import SimpleNamespace

from dqm_ml_encoders.inputs import input_arrays, resolve_columns, stack_inputs
import numpy as np
import pyarrow as pa
import pytest


def _vectors(rows: list[list[float] | None]) -> pa.Array:
    return pa.array(rows, type=pa.list_(pa.float32(), 2))


def test_order_kept() -> None:
    """Several scalar columns are stacked in the given order."""
    a = pa.array([1.0, 2.0])
    b = pa.array([10.0, 20.0])

    np.testing.assert_array_equal(stack_inputs([("a", a), ("b", b)], "enc"), [[1.0, 10.0], [2.0, 20.0]])
    np.testing.assert_array_equal(stack_inputs([("b", b), ("a", a)], "enc"), [[10.0, 1.0], [20.0, 2.0]])


def test_one_embedding_column() -> None:
    """One Embedding column gives its list size as width."""
    matrix = stack_inputs([("emb", _vectors([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))], "enc")

    assert matrix.dtype == np.float64
    np.testing.assert_array_equal(matrix, [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])


def test_one_scalar_column() -> None:
    """One scalar column gives width 1."""
    matrix = stack_inputs([("a", pa.array([1.5, 2.5]))], "enc")

    assert matrix.shape == (2, 1)


def test_int_column_accepted() -> None:
    """An integer column is read as float64, stacked with a float column."""
    matrix = stack_inputs([("n", pa.array([1, 2], type=pa.int32())), ("x", pa.array([0.5, 0.25]))], "enc")

    np.testing.assert_array_equal(matrix, [[1.0, 0.5], [2.0, 0.25]])


def test_embedding_among_several_inputs_rejected() -> None:
    """An Embedding must be the only input; the message names it."""
    inputs = [("a", pa.array([1.0])), ("emb", _vectors([[1.0, 2.0]]))]
    with pytest.raises(ValueError, match=r"\[enc\] column 'emb' is an Embedding.*must be the only input"):
        stack_inputs(inputs, "enc")


@pytest.mark.parametrize(
    ("values", "kind"),
    [
        ([1.0, None, 3.0, None], "a null"),
        ([1.0, float("nan"), 3.0, float("nan")], "NaN"),
        ([1.0, float("inf"), 3.0, float("inf")], "an infinite value"),
        ([1.0, float("-inf"), 3.0, float("-inf")], "an infinite value"),
    ],
)
def test_bad_scalar_values_named(values: list[float | None], kind: str) -> None:
    """A null, NaN, +inf or -inf stops: the message gives the column, the first row and the count."""
    inputs = [("ok", pa.array([0.0] * 4)), ("x", pa.array(values, type=pa.float64()))]
    with pytest.raises(ValueError, match=r"\[enc\] column 'x'") as info:
        stack_inputs(inputs, "enc")

    message = str(info.value)
    assert "[enc] column 'x' has 2 row(s)" in message
    assert f"first at row 1 of the batch: {kind}" in message
    assert "fill or filter the data before dqm-ml" in message


@pytest.mark.parametrize(
    ("rows", "kind"),
    [
        ([[1.0, 2.0], None, [3.0, 4.0]], "a null"),
        ([[1.0, 2.0], [None, 1.0], [3.0, 4.0]], "a null"),
        ([[1.0, 2.0], [float("nan"), 1.0], [3.0, 4.0]], "NaN"),
        ([[1.0, 2.0], [1.0, float("inf")], [3.0, 4.0]], "an infinite value"),
    ],
)
def test_bad_embedding_rows_named(rows: list[list[float | None] | None], kind: str) -> None:
    """A null row, a null value, NaN or inf in an Embedding stops with the first row and the count."""
    inputs = [("emb", _vectors(rows))]
    with pytest.raises(ValueError, match=rf"column 'emb' has 1 row\(s\).*first at row 1 of the batch: {kind}"):
        stack_inputs(inputs, "enc")


def test_string_column_rejected() -> None:
    """A non-numeric column is an error naming the column and its Arrow type."""
    inputs = [("name", pa.array(["a", "b"]))]
    with pytest.raises(ValueError, match=r"column 'name' has Arrow type string"):
        stack_inputs(inputs, "enc")


def test_slice_keeps_its_offset() -> None:
    """A sliced Embedding gives the rows of the slice, and a bad row is counted within the slice."""
    vectors = _vectors([[0.0, 0.0], [float("nan"), 0.0], [1.0, 2.0], [3.0, 4.0]])

    np.testing.assert_array_equal(stack_inputs([("emb", vectors.slice(2))], "enc"), [[1.0, 2.0], [3.0, 4.0]])
    inputs = [("emb", vectors.slice(1, 2))]
    with pytest.raises(ValueError, match="first at row 0 of the batch"):
        stack_inputs(inputs, "enc")
    scalars = pa.array([None, 5.0, 6.0])
    np.testing.assert_array_equal(stack_inputs([("x", scalars.slice(1))], "enc"), [[5.0], [6.0]])


def test_chunked_array_accepted() -> None:
    """A chunked column is combined before stacking."""
    chunked = pa.chunked_array([pa.array([1.0]), pa.array([2.0])])

    np.testing.assert_array_equal(stack_inputs([("x", chunked)], "enc"), [[1.0], [2.0]])


def test_resolve_columns_keeps_order_and_reports_missing() -> None:
    """Columns come back in ``columns.input`` order, from the batch or the generated features."""
    batch = pa.record_batch({"b": [1.0], "a": [2.0]})
    processor = SimpleNamespace(name="enc", input_columns=["a", "gen", "b"])
    generated = {"gen": pa.array([3.0])}

    columns = resolve_columns(processor, batch, generated)

    assert columns == ["a", "gen", "b"]
    np.testing.assert_array_equal(stack_inputs(input_arrays(columns, batch, generated), "enc"), [[2.0, 3.0, 1.0]])
    with pytest.raises(ValueError, match=r"\[enc\] column 'gen' not found in the batch or the generated features"):
        resolve_columns(processor, batch, {})
