"""Unit tests for the ``text_hashing`` encoder (features).

The output equals scikit-learn's ``HashingVectorizer`` with the same
settings, computed here at runtime, for each key; an empty text gives zeros
and the width is ``n_features``.
"""

from typing import Any

from dqm_ml_encoders import TextHashingProcessor
from dqm_ml_encoders.features import text_hashing as encoder_module
import numpy as np
import pyarrow as pa
import pytest
from sklearn.feature_extraction.text import HashingVectorizer

TEXTS = ["The cat sat on the mat.", "A big DOG ran; the dog ran.", "", "Café au lait", "x y z"]


def _encode(texts: list[str], **settings: Any) -> np.ndarray:
    encoder = TextHashingProcessor("hash", {"columns": {"input": ["text"]}, **settings})
    batch = pa.RecordBatch.from_arrays([pa.array(texts, type=pa.string())], names=["text"])
    out = encoder.compute_features(batch, {})["hash"]
    assert out.type == pa.list_(pa.float32(), settings["n_features"])
    return np.asarray(out.to_pylist(), dtype=np.float32)


def _sklearn(texts: list[str], **settings: Any) -> np.ndarray:
    if "ngram_range" in settings:
        settings = {**settings, "ngram_range": tuple(settings["ngram_range"])}
    return HashingVectorizer(**settings).transform(texts).toarray().astype(np.float32)


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"analyzer": "char"},
        {"analyzer": "char_wb", "ngram_range": [2, 4]},
        {"ngram_range": [1, 2]},
        {"norm": "l1"},
        {"norm": None},
        {"alternate_sign": False},
        {"lowercase": False},
        {"binary": True, "norm": None},
    ],
    ids=["defaults", "char", "char_wb_2_4", "word_1_2", "l1", "no_norm", "no_alternate_sign", "case_kept", "binary"],
)
def test_equals_hashing_vectorizer(settings: dict[str, Any]) -> None:
    """Each setting gives exactly the scikit-learn vectors (float32)."""
    np.testing.assert_array_equal(_encode(TEXTS, n_features=64, **settings), _sklearn(TEXTS, n_features=64, **settings))


def test_empty_text_and_width() -> None:
    """An empty or whitespace text gives a zero vector; the width is n_features."""
    vectors = _encode(["", "   ", "cat"], n_features=32)
    assert vectors.shape == (3, 32)
    assert not vectors[:2].any()
    assert vectors[2].any()


def test_chunked_batches_match(monkeypatch: pytest.MonkeyPatch) -> None:
    """A batch encoded in small chunks gives the same vectors."""
    texts = [f"word{i} other{i % 3}" for i in range(50)]
    whole = _encode(texts, n_features=128)
    monkeypatch.setattr(encoder_module, "CHUNK_BYTES", 128 * 4 * 7)
    np.testing.assert_array_equal(_encode(texts, n_features=128), whole)
