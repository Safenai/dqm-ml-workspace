"""Unit tests for the ``pca`` encoder (features).

The encoder is built from inline parameters and called on batches built
here; the expected projections are computed with scikit-learn at runtime.
Covers the projection with and without a scaler, whitening, an Embedding
input equal to the same values given as scalar columns, the width check on
the first batch, and the output column.
"""

from typing import Any

from dqm_ml_encoders import PcaEncoderProcessor
import numpy as np
import pyarrow as pa
import pytest
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from tests.utils.seeds import get_test_seed

COLUMNS = ["a", "b", "c", "d"]


def _data(n: int = 300, seed_offset: int = 0, shift: float = 3.0) -> np.ndarray:
    """Return correlated rows of width 4 with distinct variances and scales per column."""
    rng = np.random.default_rng(get_test_seed() + seed_offset)
    latent = rng.normal(size=(n, 4)) * np.array([4.0, 2.0, 1.0, 0.5])
    rotation, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    return (latent @ rotation.T) * np.array([1.0, 10.0, 0.1, 5.0]) + shift


def _scalars(rows: np.ndarray) -> pa.RecordBatch:
    """One float64 column per dimension, named ``a`` to ``d``."""
    return pa.RecordBatch.from_arrays([pa.array(rows[:, i]) for i in range(rows.shape[1])], names=COLUMNS)


def _embedding(rows: np.ndarray) -> pa.RecordBatch:
    """One ``FixedSizeList<float64>`` column ``emb``."""
    child = pa.array(rows.reshape(-1), type=pa.float64())
    return pa.RecordBatch.from_arrays([pa.FixedSizeListArray.from_arrays(child, rows.shape[1])], names=["emb"])


def _encoder(parameters: dict[str, Any], inputs: list[str] | None = None) -> PcaEncoderProcessor:
    config = {"columns": {"input": inputs or COLUMNS}, "encoder": parameters}
    return PcaEncoderProcessor("project", config)


def _parameters(pca: PCA, scaler: StandardScaler | None = None, whiten: bool = False) -> dict[str, Any]:
    """The ``encoder:`` block of a fitted scikit-learn PCA, after an optional scaler (the documented recipe)."""
    if scaler is None:
        parameters: dict[str, Any] = {"mean": pca.mean_.tolist()}
    else:
        parameters = {
            "mean": (scaler.mean_ + scaler.scale_ * pca.mean_).tolist(),
            "scale": scaler.scale_.tolist(),
        }
    parameters["components"] = pca.components_.tolist()
    if whiten:
        parameters["whiten"] = True
        parameters["explained_variance"] = pca.explained_variance_.tolist()
    return parameters


def _matrix(array: pa.Array) -> np.ndarray:
    return np.asarray(array.flatten().to_numpy(zero_copy_only=False), dtype=np.float64).reshape(len(array), -1)


def _project(encoder: PcaEncoderProcessor, batch: pa.RecordBatch) -> np.ndarray:
    return _matrix(encoder.compute_features(batch, {})["project"])


def test_without_scaler_equals_sklearn() -> None:
    """``mean = pca.mean_``, ``components = pca.components_``: the output is ``PCA.transform``."""
    train, rows = _data(), _data(n=50, seed_offset=1)
    pca = PCA(n_components=2).fit(train)

    projected = _project(_encoder(_parameters(pca)), _scalars(rows))

    np.testing.assert_allclose(projected, pca.transform(rows), rtol=1e-5, atol=1e-5)


def test_with_scaler_equals_sklearn() -> None:
    """The documented scaler recipe gives ``pca.transform(scaler.transform(x))``.

    ``mean = scaler.mean_ + scaler.scale_ * pca.mean_`` and ``scale = scaler.scale_``.

    The PCA is fitted on rows other than the scaler's, so ``pca.mean_`` is not zero
    and leaving it out of ``mean`` would shift the output.
    """
    scaler = StandardScaler().fit(_data())
    pca = PCA(n_components=3).fit(scaler.transform(_data(seed_offset=2, shift=5.0)))
    assert np.abs(pca.mean_).max() > 0.1
    rows = _data(n=50, seed_offset=3)

    projected = _project(_encoder(_parameters(pca, scaler)), _scalars(rows))

    np.testing.assert_allclose(projected, pca.transform(scaler.transform(rows)), rtol=1e-5, atol=1e-5)


def test_whiten_equals_sklearn() -> None:
    """``whiten: true`` with ``explained_variance``: the output is ``PCA(whiten=True).transform``."""
    train, rows = _data(), _data(n=50, seed_offset=4)
    pca = PCA(n_components=2, whiten=True).fit(train)

    projected = _project(_encoder(_parameters(pca, whiten=True)), _scalars(rows))

    np.testing.assert_allclose(projected, pca.transform(rows), rtol=1e-5, atol=1e-5)


def test_embedding_input_equals_scalar_columns() -> None:
    """One Embedding column gives the projection of the same values given as scalar columns."""
    rows = _data(n=40, seed_offset=5)
    parameters = _parameters(PCA(n_components=2).fit(_data()))

    from_columns = _project(_encoder(parameters), _scalars(rows))
    from_embedding = _project(_encoder(parameters, ["emb"]), _embedding(rows))

    np.testing.assert_array_equal(from_embedding, from_columns)


def test_embedding_of_the_wrong_width() -> None:
    """An Embedding whose width is not ``len(mean)`` fails on the first batch, with both widths."""
    parameters = _parameters(PCA(n_components=2).fit(_data()))
    encoder = _encoder(parameters, ["emb"])

    embedding = _embedding(_data(n=5)[:, :3])
    with pytest.raises(ValueError, match=r"\[project\] column 'emb' has width 3, but encoder.mean has 4 values"):
        encoder.compute_features(embedding, {})


def test_one_scalar_column() -> None:
    """One scalar column is a width-1 input."""
    encoder = _encoder({"mean": [2.0], "components": [[1.0]]}, ["a"])

    batch = pa.RecordBatch.from_arrays([pa.array([3.0, 5.0])], names=["a"])

    np.testing.assert_allclose(_project(encoder, batch), [[1.0], [3.0]])


def test_output_column() -> None:
    """The output is one ``FixedSizeList<float32>[k]`` named after the processor."""
    encoder = _encoder(_parameters(PCA(n_components=3).fit(_data())))
    out = encoder.compute_features(_scalars(_data(n=7)), {})

    assert encoder.generated_features() == ["project"]
    assert list(out) == ["project"]
    assert out["project"].type == pa.list_(pa.float32(), 3)
    assert len(out["project"]) == 7


def test_reads_generated_features_and_reset() -> None:
    """An input computed by an earlier processor is read; ``reset`` keeps the parameters."""
    rows = _data(n=10, seed_offset=6)
    parameters = _parameters(PCA(n_components=2).fit(_data()))
    encoder = _encoder(parameters, ["emb"])
    empty = pa.RecordBatch.from_arrays([pa.array(range(10))], names=["id"])

    first = _matrix(encoder.compute_features(empty, {"emb": _embedding(rows).column(0)})["project"])
    encoder.reset()
    second = _matrix(encoder.compute_features(empty, {"emb": _embedding(rows).column(0)})["project"])

    np.testing.assert_array_equal(first, second)
