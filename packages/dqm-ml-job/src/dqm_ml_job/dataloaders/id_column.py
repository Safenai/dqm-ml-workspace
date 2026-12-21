"""Checks on a loader's ``id_column``, the identifier of its rows.

The column must exist in the data file and hold no null: the features
output joins back to the input rows through it. ``id_column: false`` runs
without one, on purpose.
"""

import logging

import pyarrow as pa

logger = logging.getLogger(__name__)


def warn_no_id_column(loader: str) -> None:
    """Warn that ``loader`` sets no ``id_column``, neither a column nor ``false``.

    Args:
        loader: Loader name.
    """
    logger.warning(
        "[%s] no id_column: id_column will be required in the next release; set id_column: <column>, "
        "or id_column: false to run without traceability",
        loader,
    )


def check_id_column_exists(loader: str, id_column: str | None, columns: list[str]) -> None:
    """Fail when ``id_column`` is set but absent from ``columns``.

    Args:
        loader: Loader name.
        id_column: The loader's ``id_column`` (no check when None).
        columns: Columns of the data file.

    Raises:
        ValueError: Naming the loader and the available columns.
    """
    if id_column and id_column not in columns:
        raise ValueError(f"[{loader}] id_column '{id_column}' not found; available columns: {', '.join(columns)}")


def check_no_null_id(loader: str, id_column: str | None, batch: pa.RecordBatch, index: int) -> None:
    """Fail when the id column of ``batch`` holds a null.

    Args:
        loader: Loader (or selection) name.
        id_column: The loader's ``id_column`` (no check when None).
        batch: A batch read by the loader.
        index: 1-based number of the batch in the selection.

    Raises:
        ValueError: Naming the loader and the batch.
    """
    if id_column and id_column in batch.schema.names and batch.column(id_column).null_count:
        raise ValueError(f"[{loader}] id_column '{id_column}' has a null value in batch {index}")
