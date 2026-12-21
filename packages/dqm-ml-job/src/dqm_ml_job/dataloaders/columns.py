"""Columns a loader's batches carry, known when the loader opens its data.

The job reads them at startup to stop on a processor input column that no
loader has and no features processor produces, and before each selection to
skip the processors naming a column its loader lacks.
"""

from typing import Any


def batch_columns(columns: list[str], transforms: list[dict[str, Any]]) -> list[str]:
    """Return the columns of the batches: the data file's columns and the transform outputs.

    A transform that is not ``in_place`` adds the column ``<column>_<to_type>``
    when its column is in the data.

    Args:
        columns: Columns of the data file.
        transforms: The loader's ``transform`` entries.

    Returns:
        The column names, in data order, then the added transform columns.
    """
    added = [
        f"{t['column']}_{t['to_type']}"
        for t in transforms or []
        if t["column"] in columns and not t.get("in_place", False)
    ]
    return list(dict.fromkeys([*columns, *added]))
