"""What the ``text_tokens`` settings do in a job, and the errors it raises.

- Behaviour: ``mode`` changes the vectors; the memory line is logged once,
  with the vocabulary size and the loader's ``batch_size``.
- Errors: a null text, a non-string column, two input columns, an unknown
  tokenizer, and the removed keys.
"""

import logging
from pathlib import Path
from typing import Any

from dqm_ml_job.cli import run
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tests.utils.tokenizers import WORDPIECE_VOCAB, write_wordpiece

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
    ],
    ids=["numeric", "two_columns", "unknown_tokenizer", "fit", "max_vocab", "diagnostics", "embedding"],
)
def test_errors(files: tuple[Path, Path], tmp_path: Path, settings: dict[str, Any], match: str) -> None:
    """Each bad setting or input stops the job, naming the processor."""
    data, tokenizer = files
    processor = {"columns": {"input": ["text"]}, "tokenizer": str(tokenizer), **settings}
    job_config = _config(data, tmp_path, processor)
    with pytest.raises(ValueError, match=match):
        run(job_config)
