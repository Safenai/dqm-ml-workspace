#!/usr/bin/env python3
"""Smoke test: dqm-ml-core + dqm-ml-encoders + dqm-ml-job.

Runs the four encoders through one YAML job: ``pca`` with inline
parameters, ``tsne`` on a map pickled by this script, ``text_tokens`` with a
small WordPiece ``tokenizer.json`` built by this script (no download) and
``text_hashing``.
"""

from pathlib import Path
import pickle
import sys
import tempfile

VOCAB = ["[UNK]", "the", "cat", "dog", "sat", "on", "mat", "a", "ran", "."]
ROWS = 80


def test_encoders_with_job_import():
    """The encoders package and the job import together."""
    import dqm_ml_encoders  # noqa: F401
    from dqm_ml_job.cli import execute  # noqa: F401


def _write_tokenizer(path):
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers

    tokenizer = Tokenizer(models.WordPiece(vocab={t: i for i, t in enumerate(VOCAB)}, unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.Lowercase()
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tokenizer.save(str(path))


def _write_map(rows, path):
    import openTSNE

    affinities = openTSNE.affinity.PerplexityBasedNN(rows, perplexity=10, method="exact", random_state=0, n_jobs=1)
    init = openTSNE.initialization.pca(rows, random_state=0)
    embedding = openTSNE.TSNEEmbedding(init, affinities, random_state=0, n_jobs=1)
    embedding = embedding.optimize(n_iter=50, exaggeration=12).optimize(n_iter=50)
    with path.open("wb") as handle:
        pickle.dump(embedding, handle)


def _run(config, folder):
    from dqm_ml_job.cli import execute
    import yaml

    path = Path(folder) / "encoders.yaml"
    path.write_text(yaml.safe_dump(config))
    execute(["-p", str(path)])


def test_four_encoders():
    """One job writes the four encoder columns, each named after its processor."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    with tempfile.TemporaryDirectory() as folder:
        rng = np.random.default_rng(0)
        rows = np.vstack([rng.normal(centre, 1.0, size=(ROWS // 2, 3)) for centre in (0.0, 8.0)])
        tokenizer = Path(folder) / "tokenizer.json"
        _write_tokenizer(tokenizer)
        tsne_map = Path(folder) / "map.pkl"
        _write_map(rows, tsne_map)
        texts = ["The cat sat on the mat.", "A dog ran.", "", "the zebra sat"] * (ROWS // 4)
        data = Path(folder) / "data.parquet"
        emb = pa.FixedSizeListArray.from_arrays(pa.array(rows.astype(np.float32).ravel()), 3)
        pq.write_table(pa.table({"emb": emb, "text": texts}), data)
        features_dir = Path(folder) / "features"
        features_dir.mkdir()
        processors = [
            {
                "name": "project",
                "type": "pca",
                "columns": {"input": ["emb"]},
                "encoder": {"mean": [0.0, 0.0, 0.0], "components": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]},
            },
            {"name": "placed", "type": "tsne", "columns": {"input": ["emb"]}, "encoder": {"path": str(tsne_map)}},
            {"name": "tokens", "type": "text_tokens", "columns": {"input": ["text"]}, "tokenizer": str(tokenizer)},
            {"name": "hashed", "type": "text_hashing", "columns": {"input": ["text"]}, "n_features": 16},
        ]
        config = {
            "compute": {"log_level": "warning", "progress_bar": False, "threads": 1, "seed": 1},
            "dataloaders": {"loaders": [{"name": "src", "type": "parquet", "path": str(data), "batch_size": 32}]},
            "features": {
                "outputs": {"path": str(features_dir / "features_{}-{}.parquet")},
                "processors": processors,
            },
        }
        _run(config, folder)
        tables = [pq.read_table(p) for p in sorted(features_dir.glob("*.parquet"))]
        assert tables, "the job wrote no features file"
        table = pa.concat_tables(tables)
        assert len(table) == ROWS
        widths = {"project": 2, "placed": 2, "tokens": len(VOCAB), "hashed": 16}
        for name, width in widths.items():
            assert table.column(name).type == pa.list_(pa.float32(), width), name


if __name__ == "__main__":
    try:
        test_encoders_with_job_import()
        test_four_encoders()
        print("dqm-ml-encoders + job smoke test PASSED")
    except Exception as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
