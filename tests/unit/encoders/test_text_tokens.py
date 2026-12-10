"""Unit tests for the ``text_tokens`` encoder (features).

The encoder is called on batches built here, with small tokenizer files
written at runtime (known token ids). Covers the three weighting modes,
empty texts, the width, special tokens and truncation, chunking, the
tokenizer resolution (path, unknown name, built-in names) and the column
checks.
"""

from pathlib import Path
from typing import Any

from dqm_ml_encoders import TextTokensProcessor
from dqm_ml_encoders.features import text_tokens as encoder_module
from dqm_ml_encoders.tokenizer_file import BUILTIN_TOKENIZERS, load_tokenizer, resolve_tokenizer
import numpy as np
import pyarrow as pa
import pytest
from tests.utils.tokenizers import WORDPIECE_VOCAB, wordpiece_id, write_wordpiece

V = len(WORDPIECE_VOCAB)


@pytest.fixture
def wordpiece(tmp_path: Path) -> Path:
    """The WordPiece tokenizer file (truncation and padding stored in it)."""
    return write_wordpiece(tmp_path / "tokenizer.json")


def _encoder(path: Path | str, **config: Any) -> TextTokensProcessor:
    return TextTokensProcessor("bow", {"columns": {"input": ["text"]}, "tokenizer": str(path), **config})


def _batch(texts: list[Any], name: str = "text", kind: pa.DataType | None = None) -> pa.RecordBatch:
    return pa.RecordBatch.from_arrays([pa.array(texts, type=kind or pa.string())], names=[name])


def _matrix(array: pa.Array) -> np.ndarray:
    return np.asarray(array.to_pylist(), dtype=np.float64)


def _counts(*tokens: str) -> np.ndarray:
    row = np.zeros(V)
    for token in tokens:
        row[wordpiece_id(token)] += 1
    return row


@pytest.mark.parametrize("mode", ["counts", "frequency", "sqrt_frequency"])
def test_modes_give_exact_vectors(wordpiece: Path, mode: str) -> None:
    """Each mode weights the per-text counts of known token ids as documented."""
    out = _encoder(wordpiece, mode=mode).compute_features(_batch(["the cat sat on the mat", "dogs ran"]), {})
    counts = np.vstack([_counts("the", "cat", "sat", "on", "the", "mat"), _counts("dog", "##s", "ran")])
    expected = {
        "counts": counts,
        "frequency": counts / counts.sum(axis=1, keepdims=True),
        "sqrt_frequency": np.sqrt(counts / counts.sum(axis=1, keepdims=True)),
    }[mode]
    np.testing.assert_allclose(_matrix(out["bow"]), expected, rtol=1e-6)


def test_output_width_empty_texts_and_name(wordpiece: Path) -> None:
    """The output is a FixedSizeList<float32>[V] named after the processor; empty texts give zeros."""
    out = _encoder(wordpiece).compute_features(_batch(["", "   ", "cat"]), {})
    assert list(out) == ["bow"]
    assert out["bow"].type == pa.list_(pa.float32(), V)
    vectors = _matrix(out["bow"])
    assert not vectors[:2].any()
    assert vectors[2, wordpiece_id("cat")] == 1.0


def test_no_special_tokens_and_no_truncation(wordpiece: Path) -> None:
    """The file's truncation (4 tokens) and BERT post-processing are not applied."""
    out = _encoder(wordpiece, mode="counts").compute_features(_batch(["the cat sat on the mat"]), {})
    vector = _matrix(out["bow"])[0]
    assert vector.sum() == 6
    assert vector[wordpiece_id("[CLS]")] == vector[wordpiece_id("[SEP]")] == vector[wordpiece_id("[PAD]")] == 0


def test_chunking_does_not_change_the_result(wordpiece: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Encoding row by row gives the same vectors as in one chunk."""
    texts = ["the cat", "a big dog ran", "", "mat mat mat"]
    whole = _matrix(_encoder(wordpiece).compute_features(_batch(texts), {})["bow"])
    monkeypatch.setattr(encoder_module, "CHUNK_BYTES", 1)
    np.testing.assert_array_equal(_matrix(_encoder(wordpiece).compute_features(_batch(texts), {})["bow"]), whole)


def test_memory_line() -> None:
    """The info line gives the width, the batch size and width x batch x 12 bytes."""
    line = encoder_module.batch_memory_line("bow", 30_522, 1000)
    assert line == "text_tokens bow: 30522 columns x batch 1000 ~ 0.37 GB per batch (float32 output and float64 copy)"


def test_path_and_unknown_name(wordpiece: Path) -> None:
    """A path is used as is; any other value lists the built-in names."""
    assert resolve_tokenizer(str(wordpiece), "bow") == str(wordpiece)
    with pytest.raises(ValueError, match=r"'bert' is not a built-in tokenizer \(bert-base-uncased, "):
        _encoder("bert")


@pytest.mark.parametrize("name", list(BUILTIN_TOKENIZERS))
def test_builtin_vocabulary_sizes(name: str) -> None:
    """Each built-in tokenizer downloads at its pinned commit and has the listed vocabulary size."""
    assert load_tokenizer(resolve_tokenizer(name, "bow"), "bow").vocab_size == BUILTIN_TOKENIZERS[name][2]


def test_builtin_name_gives_full_width() -> None:
    """``bert-base-uncased`` gives vectors of width 30,522."""
    out = _encoder("bert-base-uncased").compute_features(_batch(["hello world"]), {})
    assert out["bow"].type == pa.list_(pa.float32(), 30_522)


def test_column_checks(wordpiece: Path) -> None:
    """A null, a non-string column and a missing column are errors naming the processor."""
    encoder = _encoder(wordpiece)
    batch = _batch(["cat", None])
    with pytest.raises(ValueError, match=r"\[bow\].*null.*row 1"):
        encoder.compute_features(batch, {})
    encoder = _encoder(wordpiece)
    batch = _batch([1, 2], kind=pa.int64())
    with pytest.raises(ValueError, match=r"\[bow\].*text_tokens needs a string column"):
        encoder.compute_features(batch, {})
    encoder = _encoder(wordpiece)
    batch = _batch(["cat"], name="other")
    with pytest.raises(ValueError, match=r"\[bow\] column 'text' not found"):
        encoder.compute_features(batch, {})


def test_reads_a_generated_feature_and_resets(wordpiece: Path) -> None:
    """The input can be a feature of a preceding processor; ``reset`` keeps the tokenizer."""
    encoder = _encoder(wordpiece)
    texts = pa.array(["cat"], type=pa.string())
    first = _matrix(encoder.compute_features(_batch(["x"], name="other"), {"text": texts})["bow"])
    encoder.reset()
    np.testing.assert_array_equal(_matrix(encoder.compute_features(_batch(["cat"]), {})["bow"]), first)
