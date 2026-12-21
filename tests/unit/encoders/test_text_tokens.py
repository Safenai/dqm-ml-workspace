"""Unit tests for the ``text_tokens`` encoder (features).

The encoder is called on batches built here, with small tokenizer files
written at runtime (known token ids). Covers the weighting and norm
functions on hand-computed values, the weighting modes, the reference
counts of ``tfidf`` (inline and file), empty texts, the width, special tokens and truncation, chunking, the
tokenizer resolution (path, unknown name, built-in names) and the column
checks.
"""

import json
from pathlib import Path
from typing import Any

from dqm_ml_encoders import TextTokensProcessor
from dqm_ml_encoders.features import text_tokens as encoder_module
from dqm_ml_encoders.features.text_tokens import idf_vector, normalize, weigh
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


def test_weigh_hand_computed() -> None:
    """``log1p``, ``binary`` and ``tfidf`` (each tf) on counts [2, 0, 1] with idf [1, 2, 3]."""
    counts = np.array([[2.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    idf = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(weigh(counts, "log1p")[0], [np.log(3), 0, np.log(2)])
    np.testing.assert_array_equal(weigh(counts, "binary")[0], [1, 0, 1])
    np.testing.assert_allclose(weigh(counts, "tfidf", "counts", idf)[0], [2, 0, 3])
    np.testing.assert_allclose(weigh(counts, "tfidf", "log1p", idf)[0], [np.log(3), 0, 3 * np.log(2)])
    np.testing.assert_array_equal(weigh(counts, "tfidf", "binary", idf)[0], [1, 0, 3])
    for mode in ("counts", "frequency", "sqrt_frequency", "log1p", "binary"):
        assert not weigh(counts, mode)[1].any()


def test_idf_hand_computed() -> None:
    """The idf is ln((1 + N) / (1 + df)) + 1; a token absent from the counts has df 0."""
    idf = idf_vector(3, 3, {0: 3, 1: 1})
    np.testing.assert_allclose(idf, [1.0, 1 + np.log(2), 1 + np.log(4)])


def test_normalize_hand_computed() -> None:
    """``l1`` divides by the sum of absolute values, ``l2`` by the length; zero rows stay zero."""
    vectors = np.array([[3.0, 4.0], [0.0, 0.0]])
    np.testing.assert_allclose(normalize(vectors, "l2"), [[0.6, 0.8], [0, 0]])
    np.testing.assert_allclose(normalize(vectors, "l1"), [[3 / 7, 4 / 7], [0, 0]])
    np.testing.assert_array_equal(normalize(vectors, "none"), vectors)


DF = {"texts": 4, "tokens": {wordpiece_id("the"): 3, wordpiece_id("cat"): 1}}
"""Reference counts: 4 texts, ``the`` in 3, ``cat`` in 1, every other token in none."""


def _tfidf_expected(*tokens: str) -> np.ndarray:
    idf = np.full(V, np.log(5) + 1)
    idf[wordpiece_id("the")] = np.log(5 / 4) + 1
    idf[wordpiece_id("cat")] = np.log(5 / 2) + 1
    row = _counts(*tokens) * idf
    return row / np.linalg.norm(row)


def test_tfidf_inline_and_file_give_the_same_vectors(wordpiece: Path, tmp_path: Path) -> None:
    """Inline counts and a JSON file (ids as strings) give tf x idf, L2-normalized by default."""
    inline = _encoder(wordpiece, mode="tfidf", document_frequencies=DF)
    df_file = tmp_path / "df.json"
    df_file.write_text(json.dumps({"texts": 4, "tokens": {str(i): n for i, n in DF["tokens"].items()}}))
    from_file = _encoder(wordpiece, mode="tfidf", document_frequencies={"path": str(df_file)})
    batch = _batch(["the cat sat on the mat"])
    vector = _matrix(inline.compute_features(batch, {})["bow"])[0]
    np.testing.assert_allclose(vector, _tfidf_expected("the", "cat", "sat", "on", "the", "mat"), rtol=1e-6)
    np.testing.assert_array_equal(_matrix(from_file.compute_features(batch, {})["bow"])[0], vector)


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("{", r"cannot read the document_frequencies file"),
        ('{"texts": 4, "tokens": {"5": 9}}', r"is not valid: .*outside \[0, texts = 4\]"),
        ('{"path": "x.json"}', r"must hold"),
        ('{"texts": 4, "tokens": {"99": 1}}', r"token ids \[99\] outside the tokenizer's vocabulary"),
    ],
    ids=["not_json", "df_above_n", "path_inside", "unknown_id"],
)
def test_document_frequencies_file_errors(wordpiece: Path, tmp_path: Path, content: str, match: str) -> None:
    """A file that is not JSON, holds an invalid count, or names an id outside the vocabulary stops the encoder."""
    df_file = tmp_path / "df.json"
    df_file.write_text(content)
    with pytest.raises(ValueError, match=r"(?s)\[bow\] .*" + match):
        _encoder(wordpiece, mode="tfidf", document_frequencies={"path": str(df_file)})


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
