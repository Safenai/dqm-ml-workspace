"""Angle transform (``type: angle``, features).

An angle wraps around: 359° and 1° are 2° apart, but their mean is 180°.
The sine and the cosine of the angle place it on the unit circle, where
close angles get close values on both sides of 0° (or 360°).

Each input column, a numeric column holding angles in ``unit`` (degrees
or radians), gives two float64 columns ``<column>_sin`` and
``<column>_cos`` (with ``columns.prefix`` / ``suffix``). A null stays
null, a NaN stays NaN; an infinite angle gives NaN.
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
            Two float64 columns per input column.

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
            if not (pa.types.is_integer(array.type) or pa.types.is_floating(array.type)):
                raise ValueError(
                    f"[{self.name}] column '{column}' has Arrow type {array.type}; expected a numeric column "
                    "(integer or float) holding angles"
                )
            values = np.asarray(array.fill_null(0).to_numpy(zero_copy_only=False), dtype=np.float64)
            mask = np.asarray(array.is_null().to_numpy(zero_copy_only=False), dtype=bool) if array.null_count else None
            for name, output in zip(self._outputs(column), sin_cos(values, self.unit), strict=True):
                result[name] = pa.array(output, type=pa.float64(), mask=mask)
        return result
