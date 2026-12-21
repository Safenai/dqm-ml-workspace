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
- ``sqrt_frequency``: sqrt(c / sum(c));
- ``log1p``: ln(1 + c);
- ``binary``: 1 where c > 0, else 0;
- ``tfidf``: tf(c) x idf, with tf one of c, ln(1 + c) or 1 where c > 0, and
  idf = ln((1 + N) / (1 + df)) + 1 from the reference counts given by the
  user (N reference texts, df of them containing the token; 0 when absent).

Each weighted vector is then divided by its L1 or L2 norm (``norm``;
default ``l2`` for ``log1p`` and ``tfidf``, ``none`` otherwise). A text
without tokens (empty, or whitespace only) gives a zero vector in every
mode. The vectors are wide (30,522 values for BERT): before the first
batch, the encoder logs the memory one batch takes.
"""

import json
import logging
from pathlib import Path
from typing import Any

from dqm_ml_core.api.features_processor import FeaturesProcessor
from dqm_ml_core.models.processors import DocumentFrequenciesConfig, TextTokensConfig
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


def idf_vector(width: int, texts: int, tokens: dict[int, int]) -> np.ndarray:
    """Return the smoothed idf of each token id: ln((1 + N) / (1 + df)) + 1, df 0 when absent.

    Args:
        width: Vocabulary size V.
        texts: Number of reference texts N.
        tokens: Token id to the number of reference texts containing it.

    Returns:
        V float64 values.
    """
    df = np.zeros(width, dtype=np.float64)
    if tokens:
        df[np.fromiter(tokens.keys(), dtype=np.int64)] = np.fromiter(tokens.values(), dtype=np.float64)
    return np.log((1.0 + texts) / (1.0 + df)) + 1.0


def weigh(counts: np.ndarray, mode: str, tf: str = "counts", idf: np.ndarray | None = None) -> np.ndarray:
    """Return the weighted counts of each row (float64), before the norm.

    Args:
        counts: Per-text token counts, one row per text.
        mode: ``counts``, ``frequency``, ``sqrt_frequency``, ``log1p``, ``binary`` or ``tfidf``.
        tf: The count transform of ``tfidf``: ``counts``, ``log1p`` or ``binary``.
        idf: The idf of each column (``tfidf`` only).

    Returns:
        The weighted rows; a row of zeros stays zero.
    """
    if mode in ("frequency", "sqrt_frequency"):
        totals = counts.sum(axis=1, keepdims=True)
        shares: np.ndarray = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)
        return np.sqrt(shares) if mode == "sqrt_frequency" else shares
    transform = tf if mode == "tfidf" else mode
    weighted: np.ndarray
    if transform == "log1p":
        weighted = np.log1p(counts)
    elif transform == "binary":
        weighted = (counts > 0).astype(np.float64)
    else:
        weighted = counts
    if mode == "tfidf":
        if idf is None:
            raise ValueError("tfidf needs the idf of each token")
        weighted = weighted * idf
    return weighted


def normalize(vectors: np.ndarray, norm: str) -> np.ndarray:
    """Divide each row by its L1 or L2 norm (``none``: unchanged); a zero row stays zero."""
    if norm == "none":
        return vectors
    if norm == "l1":
        lengths = np.abs(vectors).sum(axis=1, keepdims=True)
    else:
        lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    normalized: np.ndarray = np.divide(vectors, lengths, out=np.zeros_like(vectors), where=lengths > 0)
    return normalized


def read_document_frequencies(cfg: DocumentFrequenciesConfig, width: int, owner: str) -> tuple[int, dict[int, int]]:
    """Return N and the df per token id, read inline or from the JSON file, checked against the vocabulary.

    Args:
        cfg: The ``document_frequencies`` setting.
        width: Vocabulary size V of the tokenizer.
        owner: Processor name, for messages.

    Returns:
        The number of reference texts and the df per token id.

    Raises:
        ValueError: If the file cannot be read or is not valid, or a token id
            is outside the tokenizer's vocabulary.
    """
    where = "document_frequencies"
    if cfg.path is not None:
        where = f"document_frequencies file '{cfg.path}'"
        try:
            content = json.loads(Path(cfg.path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"[{owner}] cannot read the {where}: {exc}") from exc
        if not isinstance(content, dict) or "path" in content:
            raise ValueError(f'[{owner}] the {where} must hold {{"texts": N, "tokens": {{"<id>": df}}}}')
        try:
            cfg = DocumentFrequenciesConfig.model_validate(content)
        except ValueError as exc:
            raise ValueError(f"[{owner}] the {where} is not valid: {exc}") from exc
    if cfg.texts is None or cfg.tokens is None:
        raise ValueError(f'[{owner}] the {where} must hold {{"texts": N, "tokens": {{"<id>": df}}}}')
    unknown = sorted(i for i in cfg.tokens if i >= width)
    if unknown:
        raise ValueError(
            f"[{owner}] the {where} names token ids {unknown[:5]} outside the tokenizer's vocabulary "
            f"(ids 0 to {width - 1}): count them with the same tokenizer"
        )
    return cfg.texts, cfg.tokens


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
                existing file, cannot be downloaded, or is not a tokenizer file;
                or if the ``document_frequencies`` cannot be read or name a
                token id outside the vocabulary.
        """
        super().__init__(name, config)
        cfg = TextTokensConfig.model_validate({"type": "text_tokens", **self.config, "name": self.name})
        self.mode: str = cfg.mode
        self.norm: str = cfg.resolved_norm
        self.tf: str = cfg.resolved_tf
        self.tokenizer: LoadedTokenizer = load_tokenizer(resolve_tokenizer(cfg.tokenizer, self.name), self.name)
        self.width: int = self.tokenizer.vocab_size
        self.idf: np.ndarray | None = None
        if cfg.document_frequencies is not None:
            texts, tokens = read_document_frequencies(cfg.document_frequencies, self.width, self.name)
            self.idf = idf_vector(self.width, texts, tokens)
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
            vectors[first:last] = normalize(weigh(counts, self.mode, self.tf, self.idf), self.norm)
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
