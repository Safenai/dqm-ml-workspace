"""Series helpers: the Samples of a series selection as numpy arrays.

On a series selection each row of a batch is a Sample: a Window of
``read_window`` steps or a whole Series. Each channel is a list column,
``FixedSizeList<float64>`` for Windows and ``LargeList<float64>`` for whole
Series. These helpers are the one path from those columns to arrays.
A channel is read from the batch or from the features generated on it (the
sine and the cosine of an angle channel, for example).
"""

from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

if TYPE_CHECKING:
    from dqm_ml_core.models.dataloaders import SeriesConfig


def step_column(series: "SeriesConfig") -> str:
    """Name of the column giving the constant step of each Sample (float64, in seconds for timestamps)."""
    return f"{series.timestep_column}_step"


def _column(
    batch_or_features: pa.RecordBatch | Mapping[str, Any], name: str, features: Mapping[str, Any] | None = None
) -> Any:
    """The column ``name`` of ``features`` when it holds it, else of a batch or of a features mapping."""
    if features is not None and name in features:
        return features[name]
    if isinstance(batch_or_features, pa.RecordBatch):
        if name not in batch_or_features.schema.names:
            raise KeyError(f"channel '{name}' is not a column of the batch")
        return batch_or_features.column(name)
    if name not in batch_or_features:
        raise KeyError(f"channel '{name}' is not among the features")
    return batch_or_features[name]


def _values_and_lengths(column: Any, name: str) -> tuple[np.ndarray, np.ndarray]:
    """The flat float64 values of a list column and the length of each Sample."""
    if isinstance(column, pa.ChunkedArray):
        column = column.combine_chunks()
    kind = column.type
    if not (pa.types.is_fixed_size_list(kind) or pa.types.is_list(kind) or pa.types.is_large_list(kind)):
        raise TypeError(f"channel '{name}' is not a list column (type {kind}): it holds no Series values")
    lengths = np.asarray(column.value_lengths().fill_null(0).to_numpy(zero_copy_only=False), dtype=np.int64)
    flat = pc.cast(column.flatten(), pa.float64())
    return np.asarray(flat.to_numpy(zero_copy_only=False), dtype=np.float64), lengths


def _sample_names(batch_or_features: pa.RecordBatch | Mapping[str, Any], id_column: str | None) -> list[Any] | None:
    """The Series id of each Sample, when the batch carries ``id_column``."""
    if id_column is None:
        return None
    try:
        ids = _column(batch_or_features, id_column)
    except KeyError:
        return None
    return list(ids.to_pylist())


def to_series(
    batch_or_features: pa.RecordBatch | Mapping[str, Any],
    channels: Sequence[str],
    features: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the values of the channels for Samples of any length.

    Args:
        batch_or_features: A Sample batch, or the features computed on it.
        channels: The channel columns to read, in this order.
        features: The features generated on the batch (``prev_features``),
            read before the batch columns: a channel may be either.

    Returns:
        ``values`` of shape ``(total steps, C)``, float64, the Samples one
        after the other; ``offsets`` of shape ``(n + 1,)``: Sample ``i`` is
        ``values[offsets[i]:offsets[i + 1]]``.

    Raises:
        ValueError: If no channel is given, or two channels differ in length on a Sample.
    """
    if not channels:
        raise ValueError("no channel to read")
    columns = [_values_and_lengths(_column(batch_or_features, name, features), name) for name in channels]
    lengths = columns[0][1]
    for name, (_, other) in zip(channels[1:], columns[1:], strict=True):
        if not np.array_equal(other, lengths):
            raise ValueError(f"channels '{channels[0]}' and '{name}' differ in length on a Sample")
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    values = np.stack([values for values, _ in columns], axis=-1)
    return values, offsets


def to_windows(
    batch_or_features: pa.RecordBatch | Mapping[str, Any],
    channels: Sequence[str],
    id_column: str | None = None,
    features: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Return the Samples as one array of shape ``(n, W, C)``, float64.

    Windows always share their width. Whole Series do only when every Sample
    of the batch has the same length.

    Args:
        batch_or_features: A Sample batch, or the features computed on it.
        channels: The channel columns to read, in this order.
        id_column: The Series id column, used to name Samples in the error.
        features: The features generated on the batch (``prev_features``),
            read before the batch columns: a channel may be either.

    Returns:
        The values, Sample by step by channel.

    Raises:
        ValueError: If the Samples differ in length, naming two of them and their lengths.
    """
    values, offsets = to_series(batch_or_features, channels, features)
    lengths = np.diff(offsets)
    if lengths.size == 0:
        return np.zeros((0, 0, len(channels)), dtype=np.float64)
    first = int(lengths[0])
    different = np.nonzero(lengths != first)[0]
    if different.size:
        other = int(different[0])
        names = _sample_names(batch_or_features, id_column)
        a, b = (f"series '{names[0]}'", f"series '{names[other]}'") if names else ("Sample 0", f"Sample {other}")
        raise ValueError(
            f"Samples of different lengths: {a} has {first} steps, {b} has {int(lengths[other])}; "
            "this computation needs Samples of one length"
        )
    return values.reshape(lengths.size, first, len(channels))


def series_slices(ids: pa.Array | pa.ChunkedArray) -> list[slice]:
    """Return the runs of equal consecutive ids: one slice per Series, in order.

    Args:
        ids: The Series id of each row (or Sample), each Series contiguous.

    Returns:
        The slice of each run of one id.
    """
    if isinstance(ids, pa.ChunkedArray):
        ids = ids.combine_chunks()
    n = len(ids)
    if n == 0:
        return []
    if n == 1:
        return [slice(0, 1)]
    changed = pc.not_equal(ids.slice(1), ids.slice(0, n - 1)).fill_null(True)
    starts = np.concatenate([[0], np.nonzero(changed.to_numpy(zero_copy_only=False))[0] + 1, [n]])
    return [slice(int(start), int(stop)) for start, stop in pairwise(starts)]
