"""t-SNE encoder (``type: tsne``, features).

Places each input row on a t-SNE map the user built with openTSNE and saved
with ``pickle`` or ``joblib`` (``encoder.path``). dqm-ml builds no map.

The input is several scalar numeric columns, stacked in the order of
``columns.input``, or one Embedding column; its width must equal the map's
(the width of the rows the map was built on). A null, NaN or infinite value
stops the job.

Every row is placed with openTSNE's ``TSNEEmbedding.transform`` (settings
under ``transform:``), which places rows independently of each other: the
output of a row depends neither on the batch nor on the selection. Rows used
to build the map land close to, not at, their original position.

Output: one column named after the processor, a ``FixedSizeList<float32>``
of the map's dimension.

Loading a pickle runs code: load only maps you built or trust.
"""

import logging
from typing import Any

from dqm_ml_core.api.features_processor import FeaturesProcessor
from dqm_ml_core.models.processors import TsneEncoderConfig
import numpy as np
import pyarrow as pa
from typing_extensions import override

from dqm_ml_encoders.inputs import input_arrays, resolve_columns, stack_inputs

logger = logging.getLogger(__name__)

SUPPORTED_NEIGHBORS = "maps built with neighbors='annoy' or 'exact' are supported"
"""Message part for a map whose neighbor index does not expose its rows."""


def load_map(owner: str, path: str) -> tuple[Any, int]:
    """Load a pickled ``openTSNE.TSNEEmbedding`` and read its input width.

    Args:
        owner: Processor name, for messages.
        path: Pickle or joblib dump of the map.

    Returns:
        The map, and the width of the rows it was built on.

    Raises:
        ValueError: If the file cannot be read or unpickled, does not hold a
            ``TSNEEmbedding``, or its neighbor index does not expose its rows.
    """
    import joblib
    import openTSNE

    version = openTSNE.__version__
    advice = f"the installed openTSNE is {version}; build maps with the same openTSNE version"
    try:
        embedding = joblib.load(path)
    except Exception as exc:  # noqa: BLE001 (any unpickling failure is reported the same way)
        raise ValueError(f"[{owner}] cannot load the t-SNE map '{path}': {exc!r}; {advice}") from exc
    if not isinstance(embedding, openTSNE.TSNEEmbedding):
        raise ValueError(
            f"[{owner}] '{path}' holds a {type(embedding).__name__}, not an openTSNE TSNEEmbedding; {advice}"
        )
    try:
        width = int(embedding.affinities.knn_index.data.shape[1])
    except AttributeError as exc:
        raise ValueError(
            f"[{owner}] cannot read the input width of the t-SNE map '{path}' ({exc}); {SUPPORTED_NEIGHBORS}"
        ) from exc
    return embedding, width


class TsneEncoderProcessor(FeaturesProcessor):
    """Place the input rows on a t-SNE map built by the user."""

    def __init__(self, name: str = "tsne", config: dict[str, Any] | None = None) -> None:
        """Load the map and check its width against the input columns.

        Args:
            name: Name of the processor (also the output column).
            config: Configuration dictionary validated by
                :class:`~dqm_ml_core.models.processors.TsneEncoderConfig`.

        Raises:
            ValueError: If the map cannot be loaded, or its width differs from
                the number of input columns (with several inputs).
        """
        super().__init__(name, config)
        cfg = TsneEncoderConfig.model_validate({"type": "tsne", **self.config, "name": self.name})
        self.output_name: str = self.name
        self.transform_settings: dict[str, Any] = cfg.transform.model_dump()
        self.map_path = cfg.encoder.path
        self._embedding, self.map_width = load_map(self.name, self.map_path)
        self.map_dims = int(np.asarray(self._embedding).shape[1])
        inputs = list(cfg.columns.input)
        if len(inputs) > 1 and len(inputs) != self.map_width:
            raise ValueError(self._width_message(f"there are {len(inputs)} input columns {inputs}"))
        self._columns: list[str] | None = None

    def _width_message(self, input_part: str) -> str:
        return (
            f"[{self.name}] the t-SNE map '{self.map_path}' has width {self.map_width}, but {input_part}; "
            "the input must be the columns the map was built on, in the same order"
        )

    @override
    def generated_features(self) -> list[str]:
        """Return the map column, named after the processor."""
        return [self.output_name]

    @override
    def compute_features(self, batch: pa.RecordBatch, prev_features: dict[str, pa.Array]) -> dict[str, pa.Array]:
        """Place the rows on the map.

        Args:
            batch: The input pyarrow RecordBatch.
            prev_features: Features already computed by preceding processors.

        Returns:
            The map coordinates, a ``FixedSizeList<float32>`` named after the processor.

        Raises:
            ValueError: If an input column is missing or not numeric, holds a
                null, NaN or infinite value, or its width differs from the map's.
        """
        if self._columns is None:
            self._columns = resolve_columns(self, batch, prev_features)
        matrix = stack_inputs(input_arrays(self._columns, batch, prev_features), self.name)
        if matrix.shape[1] != self.map_width:
            raise ValueError(self._width_message(f"column '{self._columns[0]}' has width {matrix.shape[1]}"))
        coordinates = np.asarray(self._embedding.transform(matrix, **self.transform_settings), dtype=np.float64)
        child = pa.array(coordinates.reshape(-1).astype(np.float32), type=pa.float32())
        return {self.output_name: pa.FixedSizeListArray.from_arrays(child, type=pa.list_(pa.float32(), self.map_dims))}

    @override
    def reset(self) -> None:
        """Forget the resolved input columns; keep the map."""
        self._columns = None
