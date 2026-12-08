#!/usr/bin/env python3
"""Smoke test: dqm-ml-core + dqm-ml-encoders (no job).

Verifies that the encoders package imports with its libraries (openTSNE,
scikit-learn, tokenizers) and without PyTorch, and runs the ``pca`` and
``text_hashing`` encoders through the Python API.
"""

import importlib.util
import sys


def test_encoders_import():
    """The encoders package and its libraries import next to core."""
    import dqm_ml_core  # noqa: F401
    import dqm_ml_encoders  # noqa: F401
    import openTSNE  # noqa: F401
    import sklearn  # noqa: F401
    import tokenizers  # noqa: F401


def test_no_pytorch():
    """Installing the encoders package does not pull in PyTorch."""
    for name in ("torch", "sentence_transformers"):
        assert importlib.util.find_spec(name) is None, f"{name} must not be installed"


def test_pca_inline():
    """The ``pca`` encoder projects a vector column with inline parameters."""
    from dqm_ml_encoders import PcaEncoderProcessor
    import numpy as np
    import pyarrow as pa

    rows = np.random.default_rng(0).normal(size=(200, 4))
    flat = pa.array(rows.reshape(-1), type=pa.float64())
    batch = pa.RecordBatch.from_arrays([pa.FixedSizeListArray.from_arrays(flat, 4)], names=["emb"])
    encoder = PcaEncoderProcessor(
        "project",
        {"columns": {"input": ["emb"]}, "encoder": {"mean": [0.0] * 4, "components": [[1.0, 0, 0, 0], [0, 1.0, 0, 0]]}},
    )
    out = encoder.compute_features(batch, {})
    assert out["project"].type == pa.list_(pa.float32(), 2)
    assert len(out["project"]) == 200


def test_text_hashing():
    """The ``text_hashing`` encoder hashes the words of a text column."""
    from dqm_ml_encoders import TextHashingProcessor
    import pyarrow as pa

    batch = pa.RecordBatch.from_arrays([pa.array(["the cat sat", "a dog ran", ""])], names=["text"])
    encoder = TextHashingProcessor("hashed", {"columns": {"input": ["text"]}, "n_features": 16})
    out = encoder.compute_features(batch, {})
    assert out["hashed"].type == pa.list_(pa.float32(), 16)
    assert len(out["hashed"]) == 3


if __name__ == "__main__":
    try:
        test_encoders_import()
        test_no_pytorch()
        test_pca_inline()
        test_text_hashing()
        print("dqm-ml-encoders smoke test PASSED")
    except Exception as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
