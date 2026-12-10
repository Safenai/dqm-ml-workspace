"""Shared helpers for reading the path values of decoder columns into raw bytes.

Loaders use these helpers so processors never need filesystem access:
the path strings of the columns listed in ``decoders`` are resolved and
read here, then replaced with bytes before a batch is yielded. Decoding
the bytes (e.g. into an image) is left to the processors.
"""

from collections.abc import Callable
import difflib
from pathlib import Path
from typing import Any

from dqm_ml_core.models.global_ import ErrorsConfig
import pyarrow as pa

from dqm_ml_job.dataloaders.read_errors import on_image_read_failure

ReadBytes = Callable[[str], bytes]


def check_decoder_columns_exist(loader: str, decoders: list[dict[str, Any]], columns: list[str], file: str) -> None:
    """Fail when a decoder names a column that ``file`` does not have.

    Called when a loader opens its data, before any row is read: a decoder
    on an absent column is a configuration mistake, never skipped.

    Args:
        loader: Loader name.
        decoders: The loader's ``decoders`` entries.
        columns: Columns of the data file.
        file: The data file checked, named in the error.

    Raises:
        ValueError: Naming the loader, the column, the file and the
            available columns.
    """
    for entry in decoders:
        column = entry.get("column")
        if not column or column in columns:
            continue
        close = difflib.get_close_matches(column, columns, n=1)
        hint = f" (did you mean '{close[0]}'?)" if close else ""
        raise ValueError(
            f"[{loader}] decoder column '{column}' not found in {file}{hint}; available columns: {', '.join(columns)}"
        )


def read_path_columns(
    batch: pa.RecordBatch,
    decoders: list[dict[str, Any]],
    read_bytes: ReadBytes,
    *,
    label: str,
    errors: ErrorsConfig | None = None,
) -> pa.RecordBatch:
    """Replace the path values of decoder columns with the bytes of the files.

    A column absent from the batch is skipped: the job reads only the
    columns its processors need. Its presence in the data file is checked
    when the loader opens it (``check_decoder_columns_exist``).

    Args:
        batch: Input record batch.
        decoders: The loader's ``decoders`` entries (``column`` and
            optional ``prefix``).
        read_bytes: Callable that reads one path and returns its bytes.
        label: Loader name used in warning messages.
        errors: Policies for read failures (built-in defaults when None).

    Returns:
        A record batch with the decoder columns converted to binary.
    """
    for entry in decoders:
        column = entry.get("column")
        if not column or column not in batch.schema.names:
            continue
        column_index = batch.schema.get_field_index(column)
        values = batch.column(column_index).to_pylist()
        decoded = [
            _read_value(value, entry.get("prefix") or "", read_bytes, label, errors or ErrorsConfig())
            for value in values
        ]
        batch = batch.set_column(column_index, column, pa.array(decoded, type=pa.binary()))
    return batch


def resolve_image_path(path: str, prefix: str = "") -> str:
    """Join an image path with an optional prefix.

    Args:
        path: Image path from the data.
        prefix: Optional path prefix for the column.

    Returns:
        The joined path, or ``path`` unchanged when no prefix is set.
    """
    return f"{prefix.rstrip('/')}/{path}" if prefix else path


def read_local_bytes(path: str) -> bytes:
    """Read a local file as bytes.

    Args:
        path: File path.

    Returns:
        Raw file contents.
    """
    return Path(path).read_bytes()


def _read_value(
    value: Any,
    prefix: str,
    read_bytes: ReadBytes,
    label: str,
    errors: ErrorsConfig,
) -> bytes | None:
    """Turn one decoder value into bytes: bytes stay, a path is read.

    Args:
        value: Column value (path, bytes, or null).
        prefix: Optional path prefix for the column.
        read_bytes: Callable that reads one path and returns its bytes.
        label: Loader name used in warning messages.
        errors: Policies for read failures.

    Returns:
        Raw bytes, or ``None`` for nulls and tolerated read failures.
    """
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    full_path = resolve_image_path(str(value), prefix)
    try:
        return read_bytes(full_path)
    except Exception as exc:
        on_image_read_failure(errors, label, full_path, exc)
        return None
