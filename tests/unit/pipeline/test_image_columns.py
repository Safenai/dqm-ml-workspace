"""Unit tests for shared image column decoding helpers."""

from pathlib import Path

from dqm_ml_core.models.global_ import ErrorsConfig, TabularErrorsConfig
from dqm_ml_job.dataloaders.image_columns import read_local_bytes, read_path_columns, resolve_image_path
import pyarrow as pa
import pytest


def test_read_path_columns_reads_paths(tmp_path: Path) -> None:
    """Path values are replaced by the file contents.

    Args:
        tmp_path: Pytest fixture providing a temporary directory.
    """
    image_path = tmp_path / "image.bin"
    image_path.write_bytes(b"image-bytes")
    batch = pa.table({"image": [str(image_path), None]}).to_batches()[0]

    decoded = read_path_columns(batch, [{"column": "image"}], read_local_bytes, label="test")

    assert decoded.column("image").to_pylist() == [b"image-bytes", None]
    assert decoded.schema.field("image").type == pa.binary()


def test_read_path_columns_applies_prefix(tmp_path: Path) -> None:
    """Relative paths are joined with the configured prefix.

    Args:
        tmp_path: Pytest fixture providing a temporary directory.
    """
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    (image_dir / "image.bin").write_bytes(b"prefixed")
    batch = pa.table({"image": ["image.bin"]}).to_batches()[0]

    decoded = read_path_columns(
        batch,
        [{"column": "image", "prefix": str(image_dir) + "/"}],
        read_local_bytes,
        label="test",
    )

    assert decoded.column("image").to_pylist() == [b"prefixed"]


def test_read_path_columns_passes_through_bytes() -> None:
    """Binary columns are left untouched."""
    batch = pa.table({"image": [b"already-bytes"]}).to_batches()[0]

    decoded = read_path_columns(batch, [{"column": "image"}], read_local_bytes, label="test")

    assert decoded.column("image").to_pylist() == [b"already-bytes"]


def test_read_path_columns_skips_missing_column() -> None:
    """Entries that do not match a batch column are ignored."""
    batch = pa.table({"other": ["value"]}).to_batches()[0]

    decoded = read_path_columns(batch, [{"column": "image"}], read_local_bytes, label="test")

    assert decoded.equals(batch)


def test_read_path_columns_missing_file_yields_null(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """With ``silent_fail``, a missing file is logged and becomes a null value.

    Args:
        tmp_path: Pytest fixture providing a temporary directory.
        caplog: Pytest fixture capturing log output.
    """
    missing = tmp_path / "missing.bin"
    batch = pa.table({"image": [str(missing)]}).to_batches()[0]

    with caplog.at_level("WARNING"):
        decoded = read_path_columns(
            batch,
            [{"column": "image"}],
            read_local_bytes,
            label="test",
            errors=ErrorsConfig(tabular=TabularErrorsConfig(on_file_not_found="silent_fail")),
        )

    assert decoded.column("image").to_pylist() == [None]
    assert "failed to read image" in caplog.text


def test_read_path_columns_multiple_columns(tmp_path: Path) -> None:
    """Multiple configured columns are decoded independently.

    Args:
        tmp_path: Pytest fixture providing a temporary directory.
    """
    first = tmp_path / "first.bin"
    first.write_bytes(b"first")
    second = tmp_path / "second.bin"
    second.write_bytes(b"second")
    batch = pa.table({"first": [str(first)], "second": [str(second)]}).to_batches()[0]

    decoded = read_path_columns(
        batch,
        [{"column": "first"}, {"column": "second"}],
        read_local_bytes,
        label="test",
    )

    assert decoded.column("first").to_pylist() == [b"first"]
    assert decoded.column("second").to_pylist() == [b"second"]


@pytest.mark.parametrize(
    ("path", "prefix", "expected"),
    [
        ("image.jpg", "", "image.jpg"),
        ("image.jpg", "/data/images", "/data/images/image.jpg"),
        ("image.jpg", "/data/images/", "/data/images/image.jpg"),
    ],
)
def test_resolve_image_path(path: str, prefix: str, expected: str) -> None:
    """Prefixes are joined without duplicate separators.

    Args:
        path: Image path from the data.
        prefix: Configured path prefix.
        expected: Expected joined path.
    """
    assert resolve_image_path(path, prefix) == expected
