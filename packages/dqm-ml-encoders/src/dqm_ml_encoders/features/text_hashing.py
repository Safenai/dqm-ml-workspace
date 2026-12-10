"""Text hashing encoder (``type: text_hashing``, features).

Applies scikit-learn's ``HashingVectorizer`` to one string column: each text
becomes a vector of ``n_features`` hashed n-gram counts, with the settings of
:class:`~dqm_ml_core.models.processors.TextHashingConfig` and scikit-learn's
defaults for the rest. Nothing is fitted: the same text always gives the
same vector.

Output: a column named after the processor, a ``FixedSizeList<float32>`` of
width ``n_features``. An empty text gives a zero vector.
"""

from typing import Any

from dqm_ml_core.api.features_processor import FeaturesProcessor
from dqm_ml_core.models.processors import TextHashingConfig
import numpy as np
import pyarrow as pa
from sklearn.feature_extraction.text import HashingVectorizer
from typing_extensions import override

from dqm_ml_encoders.inputs import input_texts

CHUNK_BYTES = 64 * 1024 * 1024
"""Upper bound of the temporary dense matrix (float64) of one chunk of rows."""


class TextHashingProcessor(FeaturesProcessor):
    """Hashed n-gram counts of a text column (scikit-learn ``HashingVectorizer``)."""

    def __init__(self, name: str = "text_hashing", config: dict[str, Any] | None = None) -> None:
        """Initialize the encoder and build its vectorizer.

        Args:
            name: Name of the processor (also the output column).
            config: Configuration dictionary validated by
                :class:`~dqm_ml_core.models.processors.TextHashingConfig`.
        """
        super().__init__(name, config)
        cfg = TextHashingConfig.model_validate({"type": "text_hashing", **self.config, "name": self.name})
        self.width: int = cfg.n_features
        self.output_name: str = self.name
        self.vectorizer = HashingVectorizer(
            n_features=cfg.n_features,
            analyzer=cfg.analyzer,
            ngram_range=cfg.ngram_range,
            norm=cfg.norm,
            alternate_sign=cfg.alternate_sign,
            lowercase=cfg.lowercase,
            binary=cfg.binary,
        )

    @override
    def generated_features(self) -> list[str]:
        """Return the vector column, named after the processor."""
        return [self.output_name]

    def vectors(self, texts: list[str]) -> np.ndarray:
        """Return the hashed vectors of ``texts`` (float32), chunk by chunk.

        Args:
            texts: The texts to encode.

        Returns:
            One row of width ``n_features`` per text.
        """
        out = np.zeros((len(texts), self.width), dtype=np.float32)
        chunk = max(1, CHUNK_BYTES // (self.width * 8))
        for first in range(0, len(texts), chunk):
            last = min(first + chunk, len(texts))
            out[first:last] = self.vectorizer.transform(texts[first:last]).toarray()
        return out

    @override
    def compute_features(self, batch: pa.RecordBatch, prev_features: dict[str, pa.Array]) -> dict[str, pa.Array]:
        """Encode the input texts.

        Args:
            batch: The input pyarrow RecordBatch.
            prev_features: Features already computed by preceding processors.

        Returns:
            The vector column, a ``FixedSizeList<float32>[n_features]`` named after the processor.

        Raises:
            ValueError: If the column is missing, not a string column, or holds a null.
        """
        vectors = self.vectors(input_texts(self, batch, prev_features, "text_hashing"))
        child = pa.array(vectors.reshape(-1), type=pa.float32())
        return {self.output_name: pa.FixedSizeListArray.from_arrays(child, type=pa.list_(pa.float32(), self.width))}
