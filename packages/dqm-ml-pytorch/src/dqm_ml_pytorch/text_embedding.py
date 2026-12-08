"""Text embedding encoder (``type: text_embedding``, features).

Turns each text of one string column into the sentence embedding of a
built-in sentence-transformers model, downloaded from the Hugging Face Hub
at a pinned commit on first use. The prompt and the width are fixed per
model; texts longer than the model's limit are truncated by the library.

Output: a column named after the processor, a ``FixedSizeList<float32>`` of
the model's width.
"""

from typing import Any

from dqm_ml_core import FeaturesProcessor
from dqm_ml_core.models.processors import TextEmbeddingConfig
from dqm_ml_core.utils.text import to_texts
import numpy as np
import pyarrow as pa
from typing_extensions import override

from dqm_ml_pytorch.devices import resolve_device

BUILTIN_TEXT_MODELS: dict[str, tuple[str, str, int]] = {
    "antoinelouis/french-me5-small": ("1605fe3b64cb22dde93f30e8fbfb1889742d2753", "query: ", 384),
}
"""Built-in models: name -> (pinned commit, prompt, width)."""

ENCODE_BATCH_SIZE = 32
"""Texts the model encodes at once (sentence-transformers' default)."""


class TextEmbeddingProcessor(FeaturesProcessor):
    """Sentence embeddings of a text column (a built-in sentence-transformers model)."""

    def __init__(self, name: str = "text_embedding", config: dict[str, Any] | None = None) -> None:
        """Initialize the encoder; the model is loaded before the first batch.

        Args:
            name: Name of the processor (also the output column).
            config: Configuration dictionary validated by
                :class:`~dqm_ml_core.models.processors.TextEmbeddingConfig`.
        """
        super().__init__(name, config)
        cfg = TextEmbeddingConfig.model_validate({"type": "text_embedding", **self.config, "name": self.name})
        self.model_name: str = cfg.model
        self.revision, self.prompt, self.width = BUILTIN_TEXT_MODELS[cfg.model]
        self.output_name: str = self.name
        self.model: Any = None
        self.device = "cpu"

    @override
    def generated_features(self) -> list[str]:
        """Return the vector column, named after the processor."""
        return [self.output_name]

    def _ensure_model_loaded(self) -> None:
        """Load the model on the job's device (``compute_device`` is set after ``__init__``)."""
        if self.model is not None:
            return
        from sentence_transformers import SentenceTransformer

        self.device = resolve_device(self.compute_device)
        self.model = SentenceTransformer(self.model_name, revision=self.revision, device=self.device)

    def _texts(self, batch: pa.RecordBatch, prev_features: dict[str, pa.Array]) -> list[str]:
        """Return the texts of the one input column; check it exists, is a string column and has no null."""
        columns = self.input_columns
        if len(columns) != 1:
            raise ValueError(f"[{self.name}] a text_embedding encoder takes exactly one text column, got {columns}")
        column = columns[0]
        if column in prev_features:
            array = prev_features[column]
        elif column in batch.schema.names:
            array = batch.column(column)
        else:
            raise ValueError(f"[{self.name}] column '{column}' not found in the batch or the generated features")
        try:
            return to_texts(array, column)
        except TypeError as exc:
            raise ValueError(f"[{self.name}] {exc}; text_embedding needs a string column") from exc
        except ValueError as exc:
            raise ValueError(f"[{self.name}] {exc} (row counted within the batch)") from exc

    def vectors(self, texts: list[str]) -> np.ndarray:
        """Return the embeddings of ``texts`` (float32, one row per text).

        Raises:
            RuntimeError: If the model gives another width than the one pinned for it.
        """
        if not texts:
            return np.zeros((0, self.width), dtype=np.float32)
        self._ensure_model_loaded()
        vectors = self.model.encode(
            texts,
            prompt=self.prompt,
            batch_size=ENCODE_BATCH_SIZE,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        vectors = np.asarray(vectors, dtype=np.float32).reshape(len(texts), -1)
        if vectors.shape[1] != self.width:
            raise RuntimeError(
                f"[{self.name}] model '{self.model_name}' gave vectors of width {vectors.shape[1]}, "
                f"expected {self.width}"
            )
        return vectors

    @override
    def compute_features(self, batch: pa.RecordBatch, prev_features: dict[str, pa.Array]) -> dict[str, pa.Array]:
        """Embed the input texts.

        Args:
            batch: The input pyarrow RecordBatch.
            prev_features: Features already computed by preceding processors.

        Returns:
            The vector column, a ``FixedSizeList<float32>[width]`` named after the processor.

        Raises:
            ValueError: If the column is missing, not a string column, or holds a null.
        """
        vectors = self.vectors(self._texts(batch, prev_features))
        child = pa.array(vectors.reshape(-1), type=pa.float32())
        return {self.output_name: pa.FixedSizeListArray.from_arrays(child, type=pa.list_(pa.float32(), self.width))}
