"""Unit tests for the ``text_embedding`` encoder (features).

They use the real french-me5-small model, downloaded at its pinned commit on
first use (then cached). Covers equality with sentence-transformers, the
width and norms, an empty text, truncation, the device and the column checks.
"""

from typing import Any

from dqm_ml_pytorch import TextEmbeddingProcessor
from dqm_ml_pytorch.devices import resolve_device
from dqm_ml_pytorch.text_embedding import BUILTIN_TEXT_MODELS
import numpy as np
import pyarrow as pa
import pytest
from sentence_transformers import SentenceTransformer
import torch

MODEL = "antoinelouis/french-me5-small"
REVISION, PROMPT, WIDTH = BUILTIN_TEXT_MODELS[MODEL]
TEXTS = ["Le chat est assis sur le tapis.", "Incident sur la ligne 4 : retard de vingt minutes.", "bonjour"]


@pytest.fixture(scope="module")
def encoder() -> TextEmbeddingProcessor:
    """The encoder on CPU, with its model loaded."""
    processor = TextEmbeddingProcessor("emb", {"columns": {"input": ["text"]}, "model": MODEL})
    processor.vectors(["warm up"])
    return processor


def _batch(texts: list[Any], kind: pa.DataType | None = None) -> pa.RecordBatch:
    return pa.RecordBatch.from_arrays([pa.array(texts, type=kind or pa.string())], names=["text"])


def _matrix(array: pa.Array) -> np.ndarray:
    return np.asarray(array.to_pylist(), dtype=np.float32)


def test_equals_sentence_transformers(encoder: TextEmbeddingProcessor) -> None:
    """The output equals the model's own ``encode`` with the pinned prompt, as float32; width 384, norm 1."""
    out = encoder.compute_features(_batch(TEXTS), {})["emb"]
    assert out.type == pa.list_(pa.float32(), WIDTH)
    expected = SentenceTransformer(MODEL, revision=REVISION, device="cpu").encode(TEXTS, prompt=PROMPT)
    np.testing.assert_allclose(_matrix(out), expected.astype(np.float32), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(_matrix(out), axis=1), 1.0, rtol=1e-5)


def test_empty_text(encoder: TextEmbeddingProcessor) -> None:
    """An empty text gives a vector (the prompt alone), without error."""
    vectors = encoder.vectors(["", "chat"])
    assert vectors.shape == (2, WIDTH)
    assert np.isfinite(vectors).all()


def test_long_text_is_truncated(encoder: TextEmbeddingProcessor) -> None:
    """A text beyond the 512-token limit gives the same vector as the same text with more words appended."""
    long_text = " ".join(["mot"] * 1500)
    first, longer = encoder.vectors([long_text, long_text + " " + " ".join(["autre"] * 300)])
    np.testing.assert_allclose(first, longer, rtol=1e-5, atol=1e-6)


def test_no_text_gives_no_row(encoder: TextEmbeddingProcessor) -> None:
    """An empty batch gives an empty column of the model's width."""
    out = encoder.compute_features(_batch([]), {})["emb"]
    assert len(out) == 0
    assert out.type == pa.list_(pa.float32(), WIDTH)


def test_resolve_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """``auto`` gives ``cpu`` without CUDA; other values pass through."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == "cpu"
    assert resolve_device("cuda") == "cuda"


@pytest.mark.parametrize(
    ("batch", "match"),
    [
        (pa.RecordBatch.from_arrays([pa.array([1, 2])], names=["text"]), r"text_embedding needs a string column"),
        (pa.RecordBatch.from_arrays([pa.array(["a", None])], names=["text"]), r"null text at row 1"),
        (pa.RecordBatch.from_arrays([pa.array(["a"])], names=["other"]), r"column 'text' not found"),
    ],
    ids=["numeric", "null", "missing"],
)
def test_column_checks(encoder: TextEmbeddingProcessor, batch: pa.RecordBatch, match: str) -> None:
    """A non-string, null or missing input stops with the processor name."""
    with pytest.raises(ValueError, match=rf"\[emb\].*{match}"):
        encoder.compute_features(batch, {})
