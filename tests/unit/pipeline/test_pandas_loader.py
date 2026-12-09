"""Unit tests for the Pandas (CSV) data loader.

Tests split, exclude, and wildcard expansion for CSV data loaders
using actual CSV files written to a temporary directory.
"""

from pathlib import Path

from dqm_ml_job.dataloaders.pandas import PandasDataLoader, PandasDataSelection, _apply_pandas_transforms
import pandas as pd
import pyarrow as pa
import pytest


def _rows(selection: PandasDataSelection) -> dict[str, list[object]]:
    """All the rows a bootstrapped selection yields, by column."""
    return pa.Table.from_batches(list(selection)).to_pydict()


@pytest.fixture
def csv_path(tmp_path: Path) -> Path:
    """Write a small CSV with a category column and return its path.

    Args:
        tmp_path: Pytest fixture providing a temporary directory.

    Returns:
        Path to the created CSV file.
    """
    df = pd.DataFrame(
        {
            "category": ["a", "b", "c", "b", "a"],
            "value": [1, 2, 3, 4, 5],
        }
    )
    path = tmp_path / "test.csv"
    df.to_csv(path, index=False)
    return path


def test_get_selections_no_split(csv_path: Path) -> None:
    """Without split, returns a single selection.

    Args:
        csv_path: Fixture providing path to test CSV file.
    """
    loader = PandasDataLoader("test", {"path": str(csv_path)})
    selections = loader.get_selections()
    assert len(selections) == 1
    assert selections[0].name == "test"
    assert isinstance(selections[0], PandasDataSelection)


def test_split_selection_names(csv_path: Path) -> None:
    """Split selections are named ``<loader>_<value>``.

    Args:
        csv_path: Fixture providing path to test CSV file.
    """
    loader = PandasDataLoader("test", {"path": str(csv_path), "split": {"by": "category", "values": ["a", "c"]}})
    selections = loader.get_selections()
    assert [s.name for s in selections] == ["test_a", "test_c"]


def test_split_auto_discover(csv_path: Path) -> None:
    """Auto-discovers unique split values.

    Args:
        csv_path: Fixture providing path to test CSV file.
    """
    loader = PandasDataLoader("test", {"path": str(csv_path), "split": {"by": "category"}})
    selections = loader.get_selections()
    assert len(selections) == 3
    names = [s.name for s in selections]
    assert "test_a" in names
    assert "test_b" in names
    assert "test_c" in names


def test_split_explicit_values(csv_path: Path) -> None:
    """Explicit split values produce one selection per value.

    Args:
        csv_path: Fixture providing path to test CSV file.
    """
    loader = PandasDataLoader("test", {"path": str(csv_path), "split": {"by": "category", "values": ["a", "c"]}})
    selections = loader.get_selections()
    assert len(selections) == 2
    names = [s.name for s in selections]
    assert "test_a" in names
    assert "test_c" in names


def test_split_auto_with_exclude_literal(csv_path: Path) -> None:
    """Auto-discovered values filtered by literal exclude.

    Args:
        csv_path: Fixture providing path to test CSV file.
    """
    loader = PandasDataLoader("test", {"path": str(csv_path), "split": {"by": "category", "exclude": ["b"]}})
    selections = loader.get_selections()
    assert len(selections) == 2
    names = [s.name for s in selections]
    assert "test_a" in names
    assert "test_c" in names


def test_split_auto_with_exclude_wildcard(csv_path: Path) -> None:
    """Auto-discovered values filtered by wildcard exclude.

    Args:
        csv_path: Fixture providing path to test CSV file.
    """
    loader = PandasDataLoader("test", {"path": str(csv_path), "split": {"by": "category", "exclude": ["[ab]"]}})
    selections = loader.get_selections()
    assert len(selections) == 1
    assert selections[0].name == "test_c"


def test_split_explicit_values_with_exclude_wildcard(csv_path: Path) -> None:
    """Explicit values filtered by wildcard exclude.

    Args:
        csv_path: Fixture providing path to test CSV file.
    """
    loader = PandasDataLoader(
        "test",
        {
            "path": str(csv_path),
            "split": {"by": "category", "values": ["a", "b", "c"], "exclude": ["[ab]"]},
        },
    )
    selections = loader.get_selections()
    assert len(selections) == 1
    assert selections[0].name == "test_c"


def test_split_explicit_values_with_wildcard(csv_path: Path) -> None:
    """Wildcard patterns in split.values are expanded.

    Args:
        csv_path: Fixture providing path to test CSV file.
    """
    loader = PandasDataLoader(
        "test",
        {"path": str(csv_path), "split": {"by": "category", "values": ["a", "[bc]"]}},
    )
    selections = loader.get_selections()
    assert len(selections) == 3
    names = [s.name for s in selections]
    assert "test_a" in names
    assert "test_b" in names
    assert "test_c" in names


def test_split_filter_merging(csv_path: Path) -> None:
    """Split filter merges with existing dataloader filter.

    Args:
        csv_path: Fixture providing path to test CSV file.
    """
    loader = PandasDataLoader(
        "test",
        {
            "path": str(csv_path),
            "filters": [{"column": "value", "values": [1]}],
            "split": {"by": "category", "values": ["a"]},
        },
    )
    selections = loader.get_selections()
    assert len(selections) == 1
    assert selections[0].filters_dict == {"value": [1], "category": "a"}


def test_bootstrap_applies_filter(csv_path: Path) -> None:
    """PandasDataSelection.bootstrap filters rows according to filters_dict.

    Args:
        csv_path: Fixture providing path to test CSV file.
    """
    selection = PandasDataSelection(
        name="test_a",
        path=str(csv_path),
        filters_dict={"category": ["a"]},
    )
    selection.bootstrap()
    rows = _rows(selection)
    assert rows["category"] == ["a", "a"]
    assert rows["value"] == [1, 5]


def test_iter_yields_filtered_batch(csv_path: Path) -> None:
    """Iterating a filtered selection yields only matching rows.

    Args:
        csv_path: Fixture providing path to test CSV file.
    """
    selection = PandasDataSelection(
        name="test_b",
        path=str(csv_path),
        filters_dict={"category": ["b"]},
    )
    selection.bootstrap()
    batches = list(selection)
    assert len(batches) == 1
    assert batches[0].num_rows == 2
    assert batches[0].column("category").to_pylist() == ["b", "b"]


def test_iter_handles_chunked_string_columns(tmp_path: Path) -> None:
    """Iteration handles pandas 3 Arrow string columns split into chunks.

    A filter keeps one row in two, so each batch joins rows of two chunks
    read from the file: its string column spans several Arrow chunks.

    Args:
        tmp_path: Pytest fixture providing a temporary directory.
    """
    csv = tmp_path / "chunked.csv"
    pd.DataFrame(
        {
            "category": ["a", "x", "b", "x", "c", "x", "d", "x"],
            "value": [1, 0, 2, 0, 3, 0, 4, 0],
        }
    ).to_csv(csv, index=False)
    selection = PandasDataSelection(
        name="test", path=str(csv), filters_dict={"category": ["a", "b", "c", "d"]}, batch_size=2
    )
    selection.bootstrap()

    batches = list(selection)

    assert [batch.num_rows for batch in batches] == [2, 2]
    assert [v for batch in batches for v in batch.column("category").to_pylist()] == ["a", "b", "c", "d"]


def test_bootstrap_applies_filter_with_multiple_values(csv_path: Path) -> None:
    """PandasDataSelection.bootstrap filters rows with multiple values.

    Args:
        csv_path: Fixture providing path to test CSV file.
    """
    selection = PandasDataSelection(
        name="test_ab",
        path=str(csv_path),
        filters_dict={"category": ["a", "b"]},
    )
    selection.bootstrap()
    rows = _rows(selection)
    assert set(rows["category"]) == {"a", "b"}
    assert len(rows["category"]) == 4


def test_bootstrap_applies_filter_with_wildcard(csv_path: Path) -> None:
    """PandasDataSelection.bootstrap filters rows with wildcard pattern.

    Args:
        csv_path: Fixture providing path to test CSV file.
    """
    # Add some test data with prefixes
    df = pd.DataFrame(
        {
            "category": ["meta_a", "meta_b", "normal"],
            "value": [1, 2, 3],
        }
    )
    path = csv_path.parent / "test_wildcard.csv"
    df.to_csv(path, index=False)

    selection = PandasDataSelection(
        name="test_wildcard",
        path=str(path),
        filters_dict={"category": ["meta_*"]},
    )
    selection.bootstrap()
    rows = _rows(selection)
    assert set(rows["category"]) == {"meta_a", "meta_b"}
    assert len(rows["category"]) == 2


def test_loader_filters_with_wildcard(csv_path: Path) -> None:
    """PandasDataLoader applies wildcard filters correctly.

    Args:
        csv_path: Fixture providing path to test CSV file.
    """
    df = pd.DataFrame(
        {
            "category": ["dog_brown", "dog_black", "cat"],
            "value": [1, 2, 3],
        }
    )
    path = csv_path.parent / "test_loader_wildcard.csv"
    df.to_csv(path, index=False)

    loader = PandasDataLoader(
        "test",
        {"path": str(path), "filters": [{"column": "category", "values": ["dog_*"]}]},
    )
    selections = loader.get_selections()
    assert len(selections) == 1
    selection = selections[0]
    selection.bootstrap()
    assert set(_rows(selection)["category"]) == {"dog_brown", "dog_black"}


# ---- _apply_pandas_transforms unit tests ----


def test_apply_no_transforms(csv_path: Path) -> None:
    """Empty transform list leaves DataFrame unchanged.

    Args:
        csv_path: Fixture providing path to test CSV file.
    """
    df = pd.read_csv(str(csv_path))
    original = df.copy()
    _apply_pandas_transforms(df, [])
    pd.testing.assert_frame_equal(df, original)


def test_apply_in_place_cast(csv_path: Path) -> None:
    """in_place=True casts the column in place.

    Args:
        csv_path: Fixture providing path to test CSV file.
    """
    df = pd.read_csv(str(csv_path))
    assert df["value"].dtype == "int64"
    _apply_pandas_transforms(df, [{"column": "value", "to_type": "float64", "in_place": True}])
    assert df["value"].dtype == "float64"
    assert list(df["value"]) == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_apply_copy_cast(csv_path: Path) -> None:
    """in_place=False (default) adds new column, original unchanged.

    Args:
        csv_path: Fixture providing path to test CSV file.
    """
    df = pd.read_csv(str(csv_path))
    assert df["value"].dtype == "int64"
    _apply_pandas_transforms(df, [{"column": "value", "to_type": "float32"}])
    assert "value_float32" in df.columns
    assert df["value"].dtype == "int64"
    assert list(df["value_float32"]) == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_apply_missing_column_skipped(csv_path: Path) -> None:
    """Transform referencing a non-existent column is silently skipped.

    Args:
        csv_path: Fixture providing path to test CSV file.
    """
    df = pd.read_csv(str(csv_path))
    original = df.copy()
    _apply_pandas_transforms(df, [{"column": "nonexistent", "to_type": "float64"}])
    pd.testing.assert_frame_equal(df, original)


def test_apply_all_type_mappings(csv_path: Path) -> None:
    """All 7 supported types map to valid pandas dtypes.

    Args:
        csv_path: Fixture providing path to test CSV file.
    """
    df = pd.read_csv(str(csv_path))
    types = ["int32", "int64", "float32", "float64", "bool", "str", "categorical"]
    expected_dtypes = {
        "int32": "int32",
        "int64": "int64",
        "float32": "float32",
        "float64": "float64",
        "bool": "bool",
        "str": "string",
        "categorical": "category",
    }
    for t in types:
        df2 = df[["value"]].copy()
        _apply_pandas_transforms(df2, [{"column": "value", "to_type": t, "in_place": True}])
        assert df2["value"].dtype.name == expected_dtypes[t], f"Mismatch for {t}"


def test_apply_multiple_transforms(csv_path: Path) -> None:
    """Multiple transforms — one in_place, one copy — are both applied.

    Args:
        csv_path: Fixture providing path to test CSV file.
    """
    df = pd.read_csv(str(csv_path))
    _apply_pandas_transforms(
        df,
        [
            {"column": "value", "to_type": "float64", "in_place": True},
            {"column": "category", "to_type": "str"},
        ],
    )
    assert df["value"].dtype == "float64"
    assert "category_str" in df.columns
    assert df["category_str"].dtype == "string"


# ---- Integration tests through PandasDataLoader / PandasDataSelection ----


def test_transform_through_selection_iter(csv_path: Path) -> None:
    """PandasDataSelection.__iter__ applies transforms to RecordBatch.

    Args:
        csv_path: Fixture providing path to test CSV file.
    """
    selection = PandasDataSelection(
        name="test",
        path=str(csv_path),
        transforms=[{"column": "value", "to_type": "float64"}],
    )
    selection.bootstrap()
    batches = list(selection)
    assert len(batches) == 1
    batch = batches[0]
    assert batch.column("value_float64") is not None
    assert batch.column("value_float64").to_pylist() == [1.0, 2.0, 3.0, 4.0, 5.0]
    # Original column still present
    assert batch.schema.get_field_index("value") >= 0


def test_transform_does_not_mutate_original(csv_path: Path) -> None:
    """A second iteration gives the same batches: transforms are not applied twice.

    Args:
        csv_path: Fixture providing path to test CSV file.
    """
    selection = PandasDataSelection(
        name="test",
        path=str(csv_path),
        transforms=[{"column": "value", "to_type": "float64"}],
    )
    selection.bootstrap()
    first = _rows(selection)
    assert _rows(selection) == first


def test_image_path_column_decoded_to_bytes(tmp_path: Path) -> None:
    """Configured image columns are replaced by file bytes before iteration.

    Args:
        tmp_path: Pytest fixture providing a temporary directory.
    """
    image_path = tmp_path / "image.bin"
    image_path.write_bytes(b"image-bytes")
    csv_path = tmp_path / "data.csv"
    pd.DataFrame({"image_path": [str(image_path)]}).to_csv(csv_path, index=False)

    loader = PandasDataLoader(
        "test",
        {"path": str(csv_path), "decoders": [{"column": "image_path", "type": "image"}]},
    )
    selection = loader.get_selections()[0]
    selection.bootstrap()
    batch = next(iter(selection))

    assert batch.column("image_path").to_pylist() == [b"image-bytes"]
    assert batch.schema.field("image_path").type == pa.binary()
    assert selection.decoders == {"image_path": {"column": "image_path", "type": "image"}}
