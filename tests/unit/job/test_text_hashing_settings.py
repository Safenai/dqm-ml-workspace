"""What the ``text_hashing`` settings do in a job, and the errors it raises.

- Behaviour: ``norm: null`` gives raw signed counts (the effect of every
  other key is checked against scikit-learn in the unit tests).
- Errors: a missing or non-positive ``n_features``, ``ngram_range`` with
  min > max, an unknown ``analyzer``, a null text, two input columns.
"""

from pathlib import Path
from typing import Any

from dqm_ml_job.cli import run
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import ValidationError
import pytest

TEXTS = ["the cat sat on the mat", "a big dog ran", "dog dog", "the mat"]


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A corpus with a ``text`` column and a second text ``other``."""
    path = tmp_path_factory.mktemp("text_hashing") / "texts.parquet"
    pq.write_table(pa.table({"text": TEXTS, "other": TEXTS[::-1]}), path)
    return path


def _config(data: Path, out: Path, processor: dict[str, Any]) -> dict[str, Any]:
    return {
        "compute": {"progress_bar": False, "seed": 42},
        "dataloaders": {"loaders": [{"name": "d", "type": "parquet", "path": str(data), "batch_size": 2}]},
        "features": {
            "outputs": {"path": str(out / "features_{}.parquet")},
            "processors": [{"name": "hash", "type": "text_hashing", **processor}],
        },
    }


def test_no_norm_gives_signed_counts(data: Path, tmp_path: Path) -> None:
    """``norm: null``: each row holds signed integer counts summing (in absolute value) to its word count."""
    run(_config(data, tmp_path, {"columns": {"input": ["text"]}, "n_features": 1024, "norm": None}))
    table = pa.concat_tables([pq.read_table(p) for p in sorted(tmp_path.glob("features_*.parquet"))])
    vectors = np.asarray(table.column("hash").to_pylist(), dtype=np.float64)
    np.testing.assert_array_equal(vectors, np.round(vectors))
    assert (vectors < 0).any()
    # Words of 2+ characters ("a" is dropped); "dog dog" gives one entry of 2.
    np.testing.assert_array_equal(np.abs(vectors).sum(axis=1), [6, 3, 2, 2])
    assert np.abs(vectors[2]).max() == 2


@pytest.mark.parametrize(
    ("settings", "error", "match"),
    [
        ({"columns": {"input": ["text"]}}, ValidationError, r"n_features\n  Field required"),
        ({"columns": {"input": ["text"]}, "n_features": 0}, ValidationError, r"greater than 0"),
        (
            {"columns": {"input": ["text"]}, "n_features": 8, "ngram_range": [2, 1]},
            ValidationError,
            r"ngram_range \[2, 1\]: give 1 <= min <= max",
        ),
        ({"columns": {"input": ["text"]}, "n_features": 8, "analyzer": "words"}, ValidationError, r"'word', 'char'"),
        ({"columns": {"input": ["text", "other"]}, "n_features": 8}, ValidationError, r"exactly one text input"),
    ],
    ids=["no_n_features", "n_features_zero", "ngram_min_above_max", "unknown_analyzer", "two_columns"],
)
def test_config_errors(
    data: Path, tmp_path: Path, settings: dict[str, Any], error: type[Exception], match: str
) -> None:
    """Each bad setting stops the job at startup."""
    job_config = _config(data, tmp_path, settings)
    with pytest.raises(error, match=match):
        run(job_config)


def test_null_text_names_the_row(tmp_path: Path) -> None:
    """A null text stops the job, naming the row."""
    data = tmp_path / "nulls.parquet"
    pq.write_table(pa.table({"text": ["cat", None]}), data)
    job_config = _config(data, tmp_path, {"columns": {"input": ["text"]}, "n_features": 8})
    with pytest.raises(ValueError, match=r"\[hash\].*null.*row 1"):
        run(job_config)
