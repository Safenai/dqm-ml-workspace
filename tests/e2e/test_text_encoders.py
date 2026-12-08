"""End-to-end tests of the text encoders: a YAML job encodes a text column, then measures a gap.

``text_tokens`` runs with a ``tokenizer.json`` written at test time, and once
with the built-in ``bert-base-uncased`` (downloaded from the Hugging Face Hub
at its pinned commit, then cached); ``text_hashing`` needs no file;
``text_embedding`` downloads french-me5-small at its pinned commit.
"""

from pathlib import Path
from typing import Any

from dqm_ml_job.cli import execute
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tests.utils.seeds import get_test_seed
from tests.utils.tokenizers import WORDPIECE_VOCAB, write_wordpiece
import yaml

ROWS = 200
PARTS = ("ref_a", "ref_b", "dogs")
CAT_WORDS = ("the", "cat", "sat", "on", "a", "mat", ".")
DOG_WORDS = ("the", "dog", "ran", "on", "a", "big", "mat", ".")


def _texts(rng: np.random.Generator, words: tuple[str, ...]) -> list[str]:
    return [" ".join(rng.choice(words, size=int(rng.integers(3, 10)))) for _ in range(ROWS)]


def _write_corpus(path: Path) -> Path:
    """Two parts drawn from the cat words, one from the dog words."""
    rng = np.random.default_rng(get_test_seed())
    blocks = {"ref_a": _texts(rng, CAT_WORDS), "ref_b": _texts(rng, CAT_WORDS), "dogs": _texts(rng, DOG_WORDS)}
    texts = [text for block in blocks.values() for text in block]
    pq.write_table(pa.table({"text": texts, "part": np.repeat(list(blocks), ROWS)}), path)
    return path


def _run(
    tmp_path: Path, encoder: dict[str, Any], metric: str = "mmd_linear"
) -> tuple[dict[frozenset[str], float], pa.Table]:
    """Encode ``text`` with ``encoder`` as ``bow``, then the ``metric`` gap of every pair of parts."""
    data = _write_corpus(tmp_path / "corpus.parquet")
    config = {
        "compute": {"progress_bar": False, "seed": 42},
        "dataloaders": {
            "loaders": [
                {
                    "name": "data",
                    "type": "parquet",
                    "path": str(data),
                    "batch_size": 64,
                    "split": {"by": "part", "values": list(PARTS)},
                }
            ]
        },
        "features": {
            "outputs": {"path": str(tmp_path / "features_{}-{}.parquet"), "include": ["part"]},
            "processors": [{"name": "bow", "columns": {"input": ["text"]}, **encoder}],
        },
        "gap": {
            "outputs": {"path": str(tmp_path / "delta.parquet")},
            "processors": [
                {
                    "name": "gap",
                    "type": "domain_gap",
                    "columns": {"input": ["bow"]},
                    "distance": {"metric": metric},
                }
            ],
        },
    }
    config_path = tmp_path / "text.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    execute(["-p", str(config_path)])
    gaps = {
        frozenset((row["selection_source"], row["selection_target"])): float(row[metric])
        for row in pq.read_table(tmp_path / "delta.parquet").to_pylist()
    }
    features = pa.concat_tables([pq.read_table(p) for p in sorted(tmp_path.glob("features_data_ref_a-*.parquet"))])
    return gaps, features


def _gap(gaps: dict[frozenset[str], float], source: str, target: str) -> float:
    return gaps[frozenset((f"data_{source}", f"data_{target}"))]


def test_text_tokens_then_gap(tmp_path: Path) -> None:
    """``text_tokens`` with a ``tokenizer.json`` path: vectors over the vocabulary, a larger gap on other words."""
    tokenizer = write_wordpiece(tmp_path / "tokenizer.json")
    gaps, features = _run(tmp_path, {"type": "text_tokens", "tokenizer": str(tokenizer)})

    assert features.schema.field("bow").type == pa.list_(pa.float32(), len(WORDPIECE_VOCAB))
    vectors = np.asarray(features.column("bow").to_pylist(), dtype=np.float64)
    np.testing.assert_allclose(vectors.sum(axis=1), 1.0, rtol=1e-6)
    assert _gap(gaps, "ref_a", "dogs") > 10 * _gap(gaps, "ref_a", "ref_b")


def test_text_tokens_builtin(tmp_path: Path) -> None:
    """``text_tokens`` with the built-in ``bert-base-uncased``: 30,522 columns; the same gap order."""
    gaps, features = _run(tmp_path, {"type": "text_tokens", "tokenizer": "bert-base-uncased", "mode": "counts"})

    assert features.schema.field("bow").type == pa.list_(pa.float32(), 30_522)
    assert _gap(gaps, "ref_a", "dogs") > 10 * _gap(gaps, "ref_a", "ref_b")


def test_text_hashing_then_gap(tmp_path: Path) -> None:
    """``text_hashing``: vectors of ``n_features`` columns, unit l2 norm; the same gap order."""
    gaps, features = _run(tmp_path, {"type": "text_hashing", "n_features": 256})

    assert features.schema.field("bow").type == pa.list_(pa.float32(), 256)
    vectors = np.asarray(features.column("bow").to_pylist(), dtype=np.float64)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-6)
    assert _gap(gaps, "ref_a", "dogs") > 10 * _gap(gaps, "ref_a", "ref_b")


def test_text_embedding_then_gap(tmp_path: Path) -> None:
    """``text_embedding`` with french-me5-small: 384 columns of norm 1; ``mmd_rbf`` orders the gaps the same way."""
    gaps, features = _run(
        tmp_path, {"type": "text_embedding", "model": "antoinelouis/french-me5-small"}, metric="mmd_rbf"
    )

    assert features.schema.field("bow").type == pa.list_(pa.float32(), 384)
    vectors = np.asarray(features.column("bow").to_pylist(), dtype=np.float64)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-5)
    assert _gap(gaps, "ref_a", "dogs") > 2 * _gap(gaps, "ref_a", "ref_b")
