"""Unit tests for the Parquet data loader.

This module contains unit tests that verify the ParquetDataLoader
and ParquetDataSelection classes work correctly.
"""

from pathlib import Path
import re
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from dqm_ml_job.dataloaders.parquet import ParquetDataLoader, ParquetDataSelection
from dqm_ml_job.utils.s3 import resolve_bucket_path
import pyarrow as pa
import pyarrow.fs as fs
import pyarrow.parquet as pq
import pytest


@pytest.fixture(autouse=True)
def dummy_parquet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A ``dummy.parquet`` file in the working directory: the loader checks that its file exists."""
    monkeypatch.chdir(tmp_path)
    pq.write_table(pa.table({"category": ["a", "b"]}), tmp_path / "dummy.parquet")


def test_parquet_dataloader_get_selections_no_split() -> None:
    """Test that get_selections returns a single selection when split_by is not configured."""
    config = {"path": "dummy.parquet"}
    loader = ParquetDataLoader("test", config)
    selections = loader.get_selections()

    assert len(selections) == 1
    assert isinstance(selections[0], ParquetDataSelection)
    assert selections[0].name == "test"


def test_split_selection_names() -> None:
    """Split selections are named ``<loader>_<value>``."""
    config = {"path": "dummy.parquet", "split": {"by": "category", "values": ["a", "b"]}}
    loader = ParquetDataLoader("test", config)
    selections = loader.get_selections()

    assert [s.name for s in selections] == ["test_a", "test_b"]


@patch("pyarrow.parquet.read_table")
def test_parquet_dataloader_get_selections_auto_split(mock_read_table) -> None:
    """Test that get_selections creates multiple selections when split_by is configured.

    Args:
        mock_read_table: Mocked pyarrow.parquet.read_table.
    """
    # Mock reading table to get unique values
    mock_table = MagicMock()
    mock_table.column.return_value = pa.array(["val1", "val2", "val1"])
    mock_read_table.return_value = mock_table

    config = {"path": "dummy.parquet", "split": {"by": "category"}}
    loader = ParquetDataLoader("test", config)
    selections = loader.get_selections()

    assert len(selections) == 2
    names = [s.name for s in selections]
    assert "test_val1" in names
    assert "test_val2" in names


@patch("pyarrow.parquet.read_table")
def test_split_auto_with_exclude_literal(mock_read_table) -> None:
    """Auto-discovered split values filtered by literal exclude.

    Args:
        mock_read_table: Mocked pyarrow.parquet.read_table.
    """
    mock_table = MagicMock()
    mock_table.column.return_value = pa.array(["a", "b", "c"])
    mock_read_table.return_value = mock_table

    config = {"path": "dummy.parquet", "split": {"by": "category", "exclude": ["b"]}}
    loader = ParquetDataLoader("test", config)
    selections = loader.get_selections()

    assert len(selections) == 2
    names = [s.name for s in selections]
    assert "test_a" in names
    assert "test_c" in names


@patch("pyarrow.parquet.read_table")
def test_split_auto_with_exclude_wildcard(mock_read_table) -> None:
    """Auto-discovered split values filtered by wildcard exclude.

    Args:
        mock_read_table: Mocked pyarrow.parquet.read_table.
    """
    mock_table = MagicMock()
    mock_table.column.return_value = pa.array(["meta_x", "meta_y", "normal"])
    mock_read_table.return_value = mock_table

    config = {"path": "dummy.parquet", "split": {"by": "category", "exclude": ["meta_*"]}}
    loader = ParquetDataLoader("test", config)
    selections = loader.get_selections()

    assert len(selections) == 1
    assert selections[0].name == "test_normal"


def test_split_explicit_values() -> None:
    """Explicit split values produce one selection per value."""
    config = {"path": "dummy.parquet", "split": {"by": "category", "values": ["a", "b"]}}
    loader = ParquetDataLoader("test", config)
    selections = loader.get_selections()

    assert len(selections) == 2
    names = [s.name for s in selections]
    assert "test_a" in names
    assert "test_b" in names


def test_split_explicit_values_with_exclude_wildcard() -> None:
    """Explicit split values filtered by wildcard exclude."""
    config = {
        "path": "dummy.parquet",
        "split": {"by": "category", "values": ["a", "b", "meta_x"], "exclude": ["meta_*"]},
    }
    loader = ParquetDataLoader("test", config)
    selections = loader.get_selections()

    assert len(selections) == 2
    names = [s.name for s in selections]
    assert "test_a" in names
    assert "test_b" in names


def test_split_filter_merging() -> None:
    """Split filter merges with existing dataloader filter."""
    config = {
        "path": "dummy.parquet",
        "filters": [{"column": "other", "values": [True]}],
        "split": {"by": "category", "values": ["a"]},
    }
    loader = ParquetDataLoader("test", config)
    selections = loader.get_selections()

    assert len(selections) == 1
    assert selections[0].filters_dict == {"other": [True], "category": "a"}


@patch("pyarrow.parquet.read_table")
def test_split_explicit_values_with_wildcard(mock_read_table) -> None:
    """Wildcard patterns in split.values are expanded against available values.

    Args:
        mock_read_table: Mocked pyarrow.parquet.read_table.
    """
    mock_table = MagicMock()
    mock_table.column.return_value = pa.array(["dog_brown", "dog_black", "cat"])
    mock_read_table.return_value = mock_table

    config = {"path": "dummy.parquet", "split": {"by": "category", "values": ["cat", "dog_*"]}}
    loader = ParquetDataLoader("test", config)
    selections = loader.get_selections()

    assert len(selections) == 3
    names = [s.name for s in selections]
    assert "test_cat" in names
    assert "test_dog_brown" in names
    assert "test_dog_black" in names


def test_parquet_data_selection_bootstrap(mock_parquet_dataset) -> None:
    """Test that ParquetDataSelection.bootstrap initializes the dataset correctly.

    Args:
        mock_parquet_dataset: Fixture providing mocked ParquetDataset.
    """
    mock_ds_instance = mock_parquet_dataset.return_value
    mock_fragment = MagicMock()
    mock_fragment.count_rows.return_value = 100
    mock_ds_instance.fragments = [mock_fragment]

    selection = ParquetDataSelection("test", "dummy.parquet", filters_dict={"col1": ["val1"]})
    selection.bootstrap(["col2"])

    assert selection.samples_count == 100
    assert selection.filter_expr is not None
    # Verify filter_expr was used in ParquetDataset
    mock_parquet_dataset.assert_called_with("dummy.parquet", filters=selection.filter_expr, filesystem=None)


def test_parquet_data_selection_iter(mock_parquet_dataset) -> None:
    """Test that ParquetDataSelection iteration yields correct batches.

    Args:
        mock_parquet_dataset: Fixture providing mocked ParquetDataset.
    """
    mock_ds_instance = mock_parquet_dataset.return_value
    mock_ds_instance.files = ["file1.parquet"]

    selection = ParquetDataSelection("test", "dummy.parquet")
    selection.bootstrap(["col1"])

    mock_batch = pa.RecordBatch.from_arrays([pa.array([1, 2])], names=["col1"])

    with patch("pyarrow.parquet.ParquetFile") as mock_file:
        mock_file_instance = mock_file.return_value
        mock_file_instance.iter_batches.return_value = [mock_batch]

        batches = list(selection)
        assert len(batches) == 1
        assert batches[0].num_rows == 2


def test_parquet_data_selection_get_nb_batches(mock_parquet_dataset) -> None:
    """Test that get_nb_batches returns correct number of batches.

    Args:
        mock_parquet_dataset: Fixture providing mocked ParquetDataset.
    """
    mock_ds_instance = mock_parquet_dataset.return_value
    mock_fragment = MagicMock()
    mock_fragment.count_rows.return_value = 250
    mock_ds_instance.fragments = [mock_fragment]

    selection = ParquetDataSelection("test", "dummy.parquet", batch_size=100)
    selection.bootstrap([])

    assert selection.get_nb_batches() == 3


def test_parquet_data_selection_bootstrap_with_multiple_values(mock_parquet_dataset) -> None:
    """Test bootstrap with multiple filter values.

    Args:
        mock_parquet_dataset: Fixture providing mocked ParquetDataset.
    """
    mock_ds_instance = mock_parquet_dataset.return_value
    mock_fragment = MagicMock()
    mock_fragment.count_rows.return_value = 100
    mock_ds_instance.fragments = [mock_fragment]

    selection = ParquetDataSelection("test", "dummy.parquet", filters_dict={"col1": ["val1", "val2"]})
    selection.bootstrap(["col2"])

    assert selection.samples_count == 100
    assert selection.filter_expr is not None


def test_parquet_data_selection_bootstrap_with_wildcard(mock_parquet_dataset) -> None:
    """Test bootstrap with wildcard filter pattern.

    Args:
        mock_parquet_dataset: Fixture providing mocked ParquetDataset.
    """
    mock_ds_instance = mock_parquet_dataset.return_value
    mock_fragment = MagicMock()
    mock_fragment.count_rows.return_value = 50
    mock_ds_instance.fragments = [mock_fragment]

    selection = ParquetDataSelection("test", "dummy.parquet", filters_dict={"col1": ["meta_*"]})
    selection.bootstrap(["col2"])

    assert selection.samples_count == 50
    assert selection.filter_expr is not None


class TestParquetUtils:
    """Tests for Parquet utility functions."""

    def test_fnmatch_to_regex(self) -> None:
        """Test _fnmatch_to_regex converts wildcard pattern to valid regex."""
        from dqm_ml_job.dataloaders.parquet import _fnmatch_to_regex

        pattern = _fnmatch_to_regex("meta_*")
        re.compile(pattern)  # should be a valid regex
        assert "meta_" in pattern

    def test_resolve_pyarrow_type(self) -> None:
        """Test _resolve_pyarrow_type returns correct PyArrow types for basic types."""
        from dqm_ml_job.dataloaders.parquet import _resolve_pyarrow_type

        assert _resolve_pyarrow_type("int32") == pa.int32()
        assert _resolve_pyarrow_type("float64") == pa.float64()
        assert _resolve_pyarrow_type("bool") == pa.bool_()
        assert _resolve_pyarrow_type("str") == pa.utf8()

    def test_resolve_pyarrow_type_categorical(self) -> None:
        """Test _resolve_pyarrow_type returns dictionary type for categorical."""
        from dqm_ml_job.dataloaders.parquet import _resolve_pyarrow_type

        result = _resolve_pyarrow_type("categorical")
        assert result == pa.dictionary(pa.int32(), pa.utf8())


class TestParquetApplyTransforms:
    """Tests for ParquetDataSelection._apply_transforms method."""

    def test_in_place_transform(self) -> None:
        """Test in_place=True casts column in place."""
        transforms = [{"column": "col1", "to_type": "float32", "in_place": True}]
        selection = ParquetDataSelection("test", "dummy.parquet", transforms=transforms)
        batch = pa.RecordBatch.from_arrays([pa.array([1, 2, 3], type=pa.int64())], names=["col1"])
        result = selection._apply_transforms(batch)
        assert result.schema.field("col1").type == pa.float32()

    def test_append_transform(self) -> None:
        """Test default (in_place=False) appends new column with suffix."""
        transforms = [{"column": "col1", "to_type": "float32"}]
        selection = ParquetDataSelection("test", "dummy.parquet", transforms=transforms)
        batch = pa.RecordBatch.from_arrays([pa.array([1, 2, 3], type=pa.int64())], names=["col1"])
        result = selection._apply_transforms(batch)
        assert "col1_float32" in result.schema.names
        assert result.schema.field("col1_float32").type == pa.float32()

    def test_transform_column_not_found(self) -> None:
        """Test transform referencing non-existent column returns batch unchanged."""
        transforms = [{"column": "nonexistent", "to_type": "float32"}]
        selection = ParquetDataSelection("test", "dummy.parquet", transforms=transforms)
        batch = pa.RecordBatch.from_arrays([pa.array([1, 2, 3])], names=["col1"])
        result = selection._apply_transforms(batch)
        assert result == batch  # unchanged


class TestParquetDecodeImageColumns:
    """Tests for ParquetDataSelection._read_path_columns method."""

    def test_local_path_decoded_to_bytes(self, tmp_path: Path) -> None:
        """Local image paths are replaced by file bytes.

        Args:
            tmp_path: Pytest fixture providing a temporary directory.
        """
        image_path = tmp_path / "image.bin"
        image_path.write_bytes(b"image-bytes")
        selection = ParquetDataSelection("test", "dummy.parquet", decoders=[{"column": "image", "type": "image"}])
        batch = pa.RecordBatch.from_arrays([pa.array([str(image_path)])], names=["image"])

        result = selection._read_path_columns(batch)

        assert result.column("image").to_pylist() == [b"image-bytes"]
        assert result.schema.field("image").type == pa.binary()

    def test_prefixed_path_is_read(self, tmp_path: Path) -> None:
        """A relative path is read with the decoder ``prefix`` prepended.

        Args:
            tmp_path: Pytest fixture providing a temporary directory.
        """
        (tmp_path / "image.bin").write_bytes(b"prefixed")
        selection = ParquetDataSelection(
            "test", "dummy.parquet", decoders=[{"column": "image", "type": "image", "prefix": str(tmp_path)}]
        )
        batch = pa.RecordBatch.from_arrays([pa.array(["image.bin"])], names=["image"])

        result = selection._read_path_columns(batch)

        assert result.column("image").to_pylist() == [b"prefixed"]

    def test_bytes_pass_through(self) -> None:
        """A decoder column already holding bytes is kept as is."""
        selection = ParquetDataSelection("test", "dummy.parquet", decoders=[{"column": "image", "type": "image"}])
        batch = pa.RecordBatch.from_arrays([pa.array([b"raw"], type=pa.binary())], names=["image"])

        result = selection._read_path_columns(batch)

        assert result.column("image").to_pylist() == [b"raw"]

    def test_decoders_exposed_by_column(self) -> None:
        """The selection exposes its decoders keyed by column, for the processors."""
        decoder = {"column": "image", "type": "image", "mode": "L"}
        selection = ParquetDataSelection("test", "dummy.parquet", decoders=[decoder])

        assert selection.decoders == {"image": decoder}

    def test_missing_column_is_ignored(self) -> None:
        """Configured columns absent from the batch are skipped."""
        selection = ParquetDataSelection("test", "dummy.parquet", decoders=[{"column": "image", "type": "image"}])
        batch = pa.RecordBatch.from_arrays([pa.array(["value"])], names=["other"])

        result = selection._read_path_columns(batch)

        assert result.equals(batch)


class TestResolveBucketPath:
    """Tests for the shared S3 bucket path helper."""

    def test_non_s3_filesystem_is_unchanged(self) -> None:
        """Local filesystems keep the original path."""
        assert resolve_bucket_path(None, "images/a.jpg", None) == "images/a.jpg"

    def test_s3_path_is_prefixed_once(self) -> None:
        """S3 paths receive the bucket name exactly once."""
        filesystem = fs.S3FileSystem(anonymous=True)
        storage_config = SimpleNamespace(bucket="my-bucket")

        assert resolve_bucket_path(filesystem, "images/a.jpg", storage_config) == "my-bucket/images/a.jpg"
        assert resolve_bucket_path(filesystem, "my-bucket/images/a.jpg", storage_config) == "my-bucket/images/a.jpg"
