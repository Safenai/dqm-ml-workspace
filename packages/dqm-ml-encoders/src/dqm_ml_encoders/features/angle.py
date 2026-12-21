"""Angle transform (``type: angle``, features).

An angle wraps around: 359° and 1° are 2° apart, but their mean is 180°.
The sine and the cosine of the angle place it on the unit circle, where
close angles get close values on both sides of 0° (or 360°).

Each input column, a numeric column holding angles in ``unit`` (degrees
or radians), gives two float64 columns ``<column>_sin`` and
``<column>_cos`` (with ``columns.prefix`` / ``suffix``). A null stays
null, a NaN stays NaN; an infinite angle gives NaN.

On a series selection a channel is a list column, one list of angles per
Sample (``FixedSizeList`` for Windows, ``LargeList`` for whole Series): it
gives two list columns of the same list type, with float64 values, which
later processors read as channels.
"""

from typing import Any

from dqm_ml_core.api.features_processor import FeaturesProcessor
from dqm_ml_core.models.processors import AngleConfig
import numpy as np
import pyarrow as pa
from typing_extensions import override

OUTPUTS = ("sin", "cos")
"""The two outputs of each input column, in their order."""


def sin_cos(angles: np.ndarray, unit: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the sine and the cosine of ``angles`` given in ``unit``.

    Args:
        angles: The angles (any shape).
        unit: ``degrees`` or ``radians``.

    Returns:
        The sine and the cosine, float64, of the shape of ``angles``.
    """
    radians = np.asarray(angles, dtype=np.float64)
    if unit == "degrees":
        radians = np.deg2rad(radians)
    # An infinite angle has no sine: NaN, as numpy gives, without its warning.
    radians = np.where(np.isinf(radians), np.nan, radians)
    return np.sin(radians), np.cos(radians)


def _is_numeric(kind: pa.DataType) -> bool:
    """Whether ``kind`` is an integer or a float type."""
    return bool(pa.types.is_integer(kind) or pa.types.is_floating(kind))


class AngleProcessor(FeaturesProcessor):
    """Sine and cosine of angle columns."""

    def __init__(self, name: str = "angle", config: dict[str, Any] | None = None) -> None:
        """Initialize the transform.

        Args:
            name: Name of the processor.
            config: Configuration dictionary validated by
                :class:`~dqm_ml_core.models.processors.AngleConfig`.
        """
        super().__init__(name, config)
        cfg = AngleConfig.model_validate({"type": "angle", **self.config, "name": self.name})
        self.unit: str = cfg.unit

    def _outputs(self, column: str) -> list[str]:
        """The output names of ``column``, in the order of :data:`OUTPUTS`."""
        return [self._resolve_output_name(column, output) for output in OUTPUTS]

    @override
    def generated_features(self) -> list[str]:
        """Return the output columns of the columns written by name (patterns are matched on the data)."""
        return self.generated_columns_in([])

    @override
    def generated_columns_in(self, available: list[str]) -> list[str]:
        """Return the output columns, the input patterns matched against ``available``.

        Args:
            available: The columns the input patterns are matched against.

        Returns:
            ``<column>_sin`` and ``<column>_cos`` for each input column.
        """
        return [name for column in self.resolve_input(available) for name in self._outputs(column)]

    @override
    def compute_features(self, batch: pa.RecordBatch, prev_features: dict[str, pa.Array]) -> dict[str, pa.Array]:
        """Compute the sine and the cosine of each input column.

        Args:
            batch: The input pyarrow RecordBatch.
            prev_features: Features already computed by preceding processors.

        Returns:
            Two columns per input column: float64, or lists of float64 for a channel.

        Raises:
            ValueError: If an input column is missing or not numeric.
        """
        result: dict[str, pa.Array] = {}
        for column in self.resolve_input([*batch.schema.names, *prev_features]):
            if column in prev_features:
                array = prev_features[column]
            elif column in batch.schema.names:
                array = batch.column(column)
            else:
                raise ValueError(f"[{self.name}] column '{column}' not found in the batch or the generated features")
            if isinstance(array, pa.ChunkedArray):
                array = array.combine_chunks()
            for name, output in zip(self._outputs(column), self._sin_cos_column(column, array), strict=True):
                result[name] = output
        return result

    def _sin_cos_column(self, column: str, array: pa.Array) -> tuple[pa.Array, pa.Array]:
        """The sine and the cosine of a numeric column, or of a list column of angles (a channel).

        Args:
            column: Name of the column, for the error message.
            array: The column.

        Returns:
            The sine and the cosine: float64 columns, or list columns of the type of ``array`` with float64 values.

        Raises:
            ValueError: If the column, or the values of its lists, is not numeric.
        """
        kind = array.type
        if pa.types.is_fixed_size_list(kind) or pa.types.is_list(kind) or pa.types.is_large_list(kind):
            if not _is_numeric(kind.value_type):
                raise ValueError(
                    f"[{self.name}] column '{column}' has Arrow type {kind}; expected a numeric column "
                    "(integer or float), or a channel of numbers, holding angles"
                )
            mask = array.is_null() if array.null_count else None
            if pa.types.is_fixed_size_list(kind):
                size = kind.list_size
                values = array.values.slice(array.offset * size, len(array) * size)
                out_type = pa.list_(kind.value_field.with_type(pa.float64()), size)
                sin, cos = self._sin_cos_values(values)
                return (
                    pa.FixedSizeListArray.from_arrays(sin, type=out_type, mask=mask),
                    pa.FixedSizeListArray.from_arrays(cos, type=out_type, mask=mask),
                )
            builder = pa.LargeListArray if pa.types.is_large_list(kind) else pa.ListArray
            list_type = pa.large_list if pa.types.is_large_list(kind) else pa.list_
            out_type = list_type(kind.value_field.with_type(pa.float64()))
            sin, cos = self._sin_cos_values(array.values)
            return (
                builder.from_arrays(array.offsets, sin, type=out_type, mask=mask),
                builder.from_arrays(array.offsets, cos, type=out_type, mask=mask),
            )
        if not _is_numeric(kind):
            raise ValueError(
                f"[{self.name}] column '{column}' has Arrow type {kind}; expected a numeric column "
                "(integer or float), or a channel of numbers, holding angles"
            )
        return self._sin_cos_values(array)

    def _sin_cos_values(self, array: pa.Array) -> tuple[pa.Array, pa.Array]:
        """The sine and the cosine of a numeric array, float64, nulls kept."""
        values = np.asarray(array.fill_null(0).to_numpy(zero_copy_only=False), dtype=np.float64)
        mask = np.asarray(array.is_null().to_numpy(zero_copy_only=False), dtype=bool) if array.null_count else None
        sin, cos = sin_cos(values, self.unit)
        return pa.array(sin, type=pa.float64(), mask=mask), pa.array(cos, type=pa.float64(), mask=mask)
