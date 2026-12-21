"""PCA encoder (``type: pca``, features).

Projects the rows of the input on principal components given inline under
``encoder:`` (``mean``, optional ``scale``, ``components``, and
``explained_variance`` with ``whiten``), typically copied from a
scikit-learn ``PCA`` the user fitted. dqm-ml fits nothing.

The input is several scalar numeric columns, stacked in the order of
``columns.input``, or Embedding columns, concatenated in that order; its
width D must equal ``len(mean)``. On a time Series loader, the channels of
a Sample (Windows, or whole Series all of one length) are Embedding
columns: the input is channel-major, all the steps of the first channel,
then of the next, and the user's PCA must be fitted on that order. A null,
NaN or infinite value stops the job.

Output: one column named after the processor, a ``FixedSizeList<float32>``
of width k (the rows of ``components``), computed in float64 as
``((x - mean) / scale) @ components.T``, divided by
``sqrt(explained_variance)`` per component with ``whiten``. The output of a
row depends neither on the batch nor on the selection.
"""

from typing import TYPE_CHECKING, Any

from dqm_ml_core.api.features_processor import FeaturesProcessor
from dqm_ml_core.models.processors import PcaEncoderConfig
import numpy as np
import pyarrow as pa
from typing_extensions import override

from dqm_ml_encoders.inputs import LENGTH_HINT, input_arrays, resolve_columns, stack_inputs

if TYPE_CHECKING:
    from dqm_ml_core.models.dataloaders import SeriesConfig


class PcaEncoderProcessor(FeaturesProcessor):
    """Project the input rows on inline principal components."""

    def __init__(self, name: str = "pca", config: dict[str, Any] | None = None) -> None:
        """Initialize the encoder from its inline parameters.

        Args:
            name: Name of the processor (also the output column).
            config: Configuration dictionary validated by
                :class:`~dqm_ml_core.models.processors.PcaEncoderConfig`.
        """
        super().__init__(name, config)
        cfg = PcaEncoderConfig.model_validate({"type": "pca", **self.config, "name": self.name})
        parameters = cfg.encoder
        self.output_name: str = self.name
        self._mean = np.asarray(parameters.mean, dtype=np.float64)
        self._scale = np.asarray(parameters.scale if parameters.scale else np.ones_like(self._mean), dtype=np.float64)
        weights = np.asarray(parameters.components, dtype=np.float64)
        if parameters.whiten and parameters.explained_variance is not None:
            weights = weights / np.sqrt(np.asarray(parameters.explained_variance, dtype=np.float64))[:, None]
        self._weights = np.ascontiguousarray(weights)
        self._columns: list[str] | None = None
        self._series: SeriesConfig | None = None

    @override
    def use_series(self, series: "SeriesConfig | None") -> None:
        """Keep the ``series`` block of the next selection, to name its Series in messages.

        Args:
            series: The loader's ``series`` block, or None on a row selection.
        """
        self._series = series

    @override
    def generated_features(self) -> list[str]:
        """Return the projected column, named after the processor."""
        return [self.output_name]

    @override
    def compute_features(self, batch: pa.RecordBatch, prev_features: dict[str, pa.Array]) -> dict[str, pa.Array]:
        """Project the input rows.

        Args:
            batch: The input pyarrow RecordBatch.
            prev_features: Features already computed by preceding processors.

        Returns:
            The projection, a ``FixedSizeList<float32>[k]`` named after the processor.

        Raises:
            ValueError: If an input column is missing or not numeric, holds a
                null, NaN or infinite value, or its width differs from
                ``len(mean)``.
        """
        if self._columns is None:
            self._columns = resolve_columns(self, batch, prev_features)
        names = None
        if self._series is not None and self._series.series_id_column in batch.schema.names:
            names = batch.column(self._series.series_id_column)
        matrix = stack_inputs(input_arrays(self._columns, batch, prev_features), self.name, names)
        width = int(self._mean.shape[0])
        if matrix.shape[1] != width:
            source = (
                f"column '{self._columns[0]}' has"
                if len(self._columns) == 1
                else f"columns {self._columns} have together"
            )
            hint = f"; {LENGTH_HINT}" if self._series is not None else ""
            raise ValueError(
                f"[{self.name}] {source} width {matrix.shape[1]}, but encoder.mean has {width} values{hint}"
            )
        projected = ((matrix - self._mean) / self._scale) @ self._weights.T
        k = int(self._weights.shape[0])
        child = pa.array(projected.reshape(-1).astype(np.float32), type=pa.float32())
        return {self.output_name: pa.FixedSizeListArray.from_arrays(child, type=pa.list_(pa.float32(), k))}

    @override
    def reset(self) -> None:
        """Forget the resolved input columns; keep the parameters."""
        self._columns = None
