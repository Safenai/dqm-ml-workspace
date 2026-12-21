"""What the ``text_tokens`` settings do in a job, and the errors it raises.

- Behaviour: ``mode`` changes the vectors; ``norm`` normalizes them, with a
  default per mode; ``tf`` and ``document_frequencies`` (inline or file)
  set the two factors of ``tfidf``; the memory line is logged once, with
  the vocabulary size and the loader's ``batch_size``.
- Errors: a null text, a non-string column, two input columns, an unknown
  tokenizer, the removed keys, the ``tfidf`` keys on another mode, and
  invalid reference counts.
"""

import json
import logging
from pathlib import Path
from typing import Any

from dqm_ml_job.cli import run
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tests.utils.tokenizers import WORDPIECE_VOCAB, wordpiece_id, write_wordpiece

TEXTS = ["the cat sat on the mat", "a big dog ran", "dogs dogs", "the mat"]


@pytest.fixture(scope="module")
def files(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """A corpus (``text``, a numeric ``n``, a second text ``other``) and a WordPiece tokenizer file."""
    folder = tmp_path_factory.mktemp("text_tokens")
    data = folder / "texts.parquet"
    pq.write_table(pa.table({"text": TEXTS, "other": TEXTS[::-1], "n": [1, 2, 3, 4]}), data)
    return data, write_wordpiece(folder / "tokenizer.json")


def _config(data: Path, out: Path, processor: dict[str, Any], batch_size: int = 2) -> dict[str, Any]:
    return {
        "compute": {"progress_bar": False, "seed": 42},
        "dataloaders": {"loaders": [{"name": "d", "type": "parquet", "path": str(data), "batch_size": batch_size}]},
        "features": {
            "outputs": {"path": str(out / "features_{}.parquet"), "include": ["n"]},
            "processors": [{"name": "bow", "type": "text_tokens", **processor}],
        },
    }


def _encode(files: tuple[Path, Path], out: Path, batch_size: int = 2, **settings: Any) -> np.ndarray:
    data, tokenizer = files
    processor = {"columns": {"input": ["text"]}, "tokenizer": str(tokenizer), **settings}
    run(_config(data, out, processor, batch_size))
    table = pa.concat_tables([pq.read_table(p) for p in sorted(out.glob("features_*.parquet"))])
    return np.asarray(table.column("bow").to_pylist(), dtype=np.float64)


def test_mode_changes_the_vectors(files: tuple[Path, Path], tmp_path: Path) -> None:
    """``counts`` gives integer counts; the default ``frequency`` gives shares summing to 1."""
    counts = _encode(files, tmp_path / "counts", mode="counts")
    frequency = _encode(files, tmp_path / "frequency")
    assert counts.shape == (4, len(WORDPIECE_VOCAB))
    np.testing.assert_allclose(frequency, counts / counts.sum(axis=1, keepdims=True), rtol=1e-6)
    assert not np.allclose(counts, frequency)


def _unit_rows(vectors: np.ndarray, norm: str) -> np.ndarray:
    lengths = np.abs(vectors).sum(axis=1) if norm == "l1" else np.linalg.norm(vectors, axis=1)
    return vectors / lengths[:, None]


def test_norm_and_its_default_per_mode(files: tuple[Path, Path], tmp_path: Path) -> None:
    """``norm`` divides each row by its L1 or L2 norm; ``log1p`` defaults to ``l2``, ``binary`` to ``none``."""
    counts = _encode(files, tmp_path / "counts", mode="counts")
    for norm in ("l1", "l2"):
        normalized = _encode(files, tmp_path / norm, mode="counts", norm=norm)
        np.testing.assert_allclose(normalized, _unit_rows(counts, norm), rtol=1e-6)
    log1p = _encode(files, tmp_path / "log1p", mode="log1p")
    np.testing.assert_allclose(log1p, _unit_rows(np.log1p(counts), "l2"), rtol=1e-6)
    raw_log1p = _encode(files, tmp_path / "log1p_none", mode="log1p", norm="none")
    np.testing.assert_allclose(raw_log1p, np.log1p(counts), rtol=1e-6)
    np.testing.assert_array_equal(_encode(files, tmp_path / "binary", mode="binary"), counts > 0)


DF = {"texts": 10, "tokens": {wordpiece_id("the"): 10, wordpiece_id("dog"): 1}}
"""Reference counts: 10 texts, ``the`` in all, ``dog`` in 1, every other token in none."""


def _idf() -> np.ndarray:
    idf = np.full(len(WORDPIECE_VOCAB), np.log(11) + 1)
    idf[wordpiece_id("the")] = 1.0
    idf[wordpiece_id("dog")] = np.log(11 / 2) + 1
    return idf


def test_tfidf_tf_and_document_frequencies(files: tuple[Path, Path], tmp_path: Path) -> None:
    """``tfidf`` multiplies tf by the idf of ``document_frequencies``, inline or from a JSON file."""
    counts = _encode(files, tmp_path / "counts", mode="counts")
    tfidf = _encode(files, tmp_path / "tfidf", mode="tfidf", document_frequencies=DF)
    np.testing.assert_allclose(tfidf, _unit_rows(counts * _idf(), "l2"), rtol=1e-6)
    expected_tf = {"log1p": np.log1p(counts), "binary": (counts > 0).astype(float)}
    for tf, weights in expected_tf.items():
        vectors = _encode(files, tmp_path / tf, mode="tfidf", tf=tf, norm="none", document_frequencies=DF)
        np.testing.assert_allclose(vectors, weights * _idf(), rtol=1e-6)
    df_file = tmp_path / "df.json"
    df_file.write_text(json.dumps({"texts": 10, "tokens": {str(i): n for i, n in DF["tokens"].items()}}))
    from_file = _encode(files, tmp_path / "file", mode="tfidf", document_frequencies={"path": str(df_file)})
    np.testing.assert_array_equal(from_file, tfidf)


def test_memory_line_logged_once(files: tuple[Path, Path], tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """The memory line is logged once, before the first batch, with V and the loader's batch_size."""
    with caplog.at_level(logging.INFO):
        _encode(files, tmp_path, batch_size=3)
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("text_tokens bow:")]
    expected = f"text_tokens bow: {len(WORDPIECE_VOCAB)} columns x batch 3 ~ 5.4e-07 GB per batch"
    assert lines == [f"{expected} (float32 output and float64 copy)"]


def test_null_text_names_the_row(files: tuple[Path, Path], tmp_path: Path) -> None:
    """A null text stops the job, naming the row."""
    _, tokenizer = files
    data = tmp_path / "nulls.parquet"
    pq.write_table(pa.table({"text": ["cat", None], "n": [1, 2]}), data)
    job_config = _config(data, tmp_path, {"columns": {"input": ["text"]}, "tokenizer": str(tokenizer)})
    with pytest.raises(ValueError, match=r"\[bow\].*null.*row 1"):
        run(job_config)


@pytest.mark.parametrize(
    ("settings", "match"),
    [
        ({"columns": {"input": ["n"]}}, r"text_tokens needs a string column"),
        ({"columns": {"input": ["text", "other"]}}, r"takes exactly one text input column"),
        ({"tokenizer": "bert"}, r"'bert' is not a built-in tokenizer"),
        ({"fit": {"path": "m.parquet"}}, r"'fit' was removed"),
        ({"max_vocab": 10}, r"'max_vocab' was removed"),
        ({"diagnostics": True}, r"'diagnostics' was removed"),
        ({"embedding": {"max_vocab": 10}}, r"'embedding' was removed: set mode at the top level"),
        ({"tf": "log1p"}, r"\[bow\] tf applies to mode tfidf only, not to mode frequency"),
        (
            {"mode": "counts", "document_frequencies": DF},
            r"\[bow\] document_frequencies applies to mode tfidf only, not to mode counts",
        ),
        ({"mode": "tfidf"}, r"\[bow\] mode tfidf needs document_frequencies"),
        (
            {"mode": "tfidf", "document_frequencies": {"texts": 2, "tokens": {4: 3}}},
            r"document_frequencies of token ids \[4\] are outside \[0, texts = 2\]",
        ),
        (
            {"mode": "tfidf", "document_frequencies": {"texts": 0, "tokens": {}}},
            r"greater than 0",
        ),
        (
            {"mode": "tfidf", "document_frequencies": {"texts": 2, "tokens": {99: 1}}},
            r"\[bow\] the document_frequencies names token ids \[99\] outside the tokenizer's vocabulary",
        ),
        (
            {"mode": "tfidf", "document_frequencies": {"path": "df.json", "texts": 2, "tokens": {}}},
            r"takes either path, or texts and tokens, not both",
        ),
        (
            {"mode": "tfidf", "document_frequencies": {"path": "missing.json"}},
            r"\[bow\] cannot read the document_frequencies file 'missing.json'",
        ),
    ],
    ids=[
        "numeric",
        "two_columns",
        "unknown_tokenizer",
        "fit",
        "max_vocab",
        "diagnostics",
        "embedding",
        "tf_without_tfidf",
        "document_frequencies_without_tfidf",
        "tfidf_without_document_frequencies",
        "df_above_texts",
        "no_texts",
        "unknown_token_id",
        "path_and_inline",
        "missing_file",
    ],
)
def test_errors(files: tuple[Path, Path], tmp_path: Path, settings: dict[str, Any], match: str) -> None:
    """Each bad setting or input stops the job, naming the processor."""
    data, tokenizer = files
    processor = {"columns": {"input": ["text"]}, "tokenizer": str(tokenizer), **settings}
    job_config = _config(data, tmp_path, processor)
    with pytest.raises(ValueError, match=match):
        run(job_config)
