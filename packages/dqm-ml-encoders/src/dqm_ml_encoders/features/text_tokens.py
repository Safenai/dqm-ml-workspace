"""Text tokens encoder (``type: text_tokens``, features).

Turns each text of one string column into weighted token counts over the
whole vocabulary of a Hugging Face tokenizer: a built-in tokenizer
(downloaded at a pinned commit on first use) or a ``tokenizer.json`` file.
Truncation and padding stored in the file are switched off, and special
tokens are not added.

Output: a column named after the processor, a ``FixedSizeList<float32>``
of width V (the tokenizer's vocabulary size, added tokens included),
computed in float64 from the per-text counts c:

- ``counts``: c;
- ``frequency``: c / sum(c), each token's share of the text;
- ``sqrt_frequency``: sqrt(c / sum(c)).

A text without tokens (empty, or whitespace only) gives a zero vector in
every mode. The vectors are wide (30,522 values for BERT): before the first
batch, the encoder logs the memory one batch takes.
"""

import logging
from typing import Any

from dqm_ml_core.api.features_processor import FeaturesProcessor
from dqm_ml_core.models.processors import TextTokensConfig
import numpy as np
import pyarrow as pa
from typing_extensions import override

from dqm_ml_encoders.inputs import input_texts
from dqm_ml_encoders.tokenizer_file import LoadedTokenizer, flatten_ids, load_tokenizer, resolve_tokenizer

logger = logging.getLogger(__name__)

CHUNK_BYTES = 64 * 1024 * 1024
"""Upper bound of the temporary per-chunk count matrix (float64)."""

BYTES_PER_VALUE = 12
"""Bytes per output value while a batch is encoded: the float32 output and a float64 copy."""


def batch_memory_line(name: str, width: int, batch_size: int) -> str:
    """Return the info line giving the memory of one encoded batch."""
    gigabytes = width * batch_size * BYTES_PER_VALUE / 1e9
    return (
        f"text_tokens {name}: {width} columns x batch {batch_size} ~ {gigabytes:.2g} GB per batch "
        "(float32 output and float64 copy)"
    )


class TextTokensProcessor(FeaturesProcessor):
    """Weighted token counts of a text column over a tokenizer's whole vocabulary."""

    def __init__(self, name: str = "text_tokens", config: dict[str, Any] | None = None) -> None:
        """Initialize the encoder and load the tokenizer.

        Args:
            name: Name of the processor (also the output column).
            config: Configuration dictionary validated by
                :class:`~dqm_ml_core.models.processors.TextTokensConfig`.

        Raises:
            ValueError: If the tokenizer is neither a built-in name nor an
                existing file, cannot be downloaded, or is not a tokenizer file.
        """
        super().__init__(name, config)
        cfg = TextTokensConfig.model_validate({"type": "text_tokens", **self.config, "name": self.name})
        self.mode: str = cfg.mode
        self.tokenizer: LoadedTokenizer = load_tokenizer(resolve_tokenizer(cfg.tokenizer, self.name), self.name)
        self.width: int = self.tokenizer.vocab_size
        self.output_name: str = self.name
        self._logged = False

    @override
    def generated_features(self) -> list[str]:
        """Return the vector column, named after the processor."""
        return [self.output_name]

    def weighted(self, flat: np.ndarray, lengths: np.ndarray) -> np.ndarray:
        """Return the weighted count vectors (float32, width V), chunk by chunk.

        Args:
            flat: Token ids of all texts, concatenated.
            lengths: Number of tokens of each text.

        Returns:
            One row per text.
        """
        n = int(lengths.size)
        width = self.width
        vectors = np.zeros((n, width), dtype=np.float32)
        chunk = max(1, CHUNK_BYTES // (width * 8))
        ends = np.cumsum(lengths)
        starts = ends - lengths
        for first in range(0, n, chunk):
            last = min(first + chunk, n)
            ids = flat[starts[first] : ends[last - 1]]
            rows = np.repeat(np.arange(last - first), lengths[first:last])
            flat_counts = np.bincount(rows * width + ids, minlength=(last - first) * width)
            counts = flat_counts.reshape(last - first, width).astype(np.float64)
            if self.mode != "counts":
                totals = lengths[first:last, None].astype(np.float64)
                counts = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)
                if self.mode == "sqrt_frequency":
                    counts = np.sqrt(counts)
            vectors[first:last] = counts
        return vectors

    @override
    def compute_features(self, batch: pa.RecordBatch, prev_features: dict[str, pa.Array]) -> dict[str, pa.Array]:
        """Encode the input texts.

        Args:
            batch: The input pyarrow RecordBatch.
            prev_features: Features already computed by preceding processors.

        Returns:
            The vector column, a ``FixedSizeList<float32>[V]`` named after the processor.

        Raises:
            ValueError: If the column is missing, not a string column, or holds a null.
        """
        if not self._logged:
            logger.info(batch_memory_line(self.name, self.width, self.compute_batch_size or batch.num_rows))
            self._logged = True
        texts = input_texts(self, batch, prev_features, "text_tokens")
        flat, lengths = flatten_ids(self.tokenizer.encode(texts))
        vectors = self.weighted(flat, lengths)
        child = pa.array(vectors.reshape(-1), type=pa.float32())
        return {self.output_name: pa.FixedSizeListArray.from_arrays(child, type=pa.list_(pa.float32(), self.width))}
