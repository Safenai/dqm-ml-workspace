"""Unit tests for the ``tsne`` encoder (features).

A small openTSNE map is built and pickled at runtime; the encoder is called
on batches built here. Covers the placement (equal to openTSNE's
``transform``), pickle and joblib files, the width of annoy and exact maps,
and the errors on a file that is not a usable map.
"""

from pathlib import Path
import pickle
import re
from typing import Any

from dqm_ml_encoders import TsneEncoderProcessor
import numpy as np
import openTSNE
import pyarrow as pa
import pytest
from tests.utils.tsne_maps import COLUMNS, build_map, clustered_rows, save_map

INSTALLED = re.escape(openTSNE.__version__)


@pytest.fixture(scope="module")
def rows() -> np.ndarray:
    """The rows the map is built on."""
    return clustered_rows()


@pytest.fixture(scope="module")
def embedding(rows: np.ndarray) -> Any:
    """A small exact map of ``rows``."""
    return build_map(rows)


@pytest.fixture(scope="module")
def map_file(tmp_path_factory: pytest.TempPathFactory, embedding: Any) -> Path:
    """The map, pickled."""
    return save_map(embedding, tmp_path_factory.mktemp("tsne_map") / "map.pkl")


def _encoder(path: Path, inputs: list[str] | None = None, **config: Any) -> TsneEncoderProcessor:
    return TsneEncoderProcessor(
        "xy", {"columns": {"input": inputs or COLUMNS}, "encoder": {"path": str(path)}, **config}
    )


def _scalars(rows: np.ndarray) -> pa.RecordBatch:
    return pa.RecordBatch.from_arrays([pa.array(rows[:, i]) for i in range(rows.shape[1])], names=COLUMNS)


def _embedding_batch(rows: np.ndarray) -> pa.RecordBatch:
    child = pa.array(rows.reshape(-1), type=pa.float64())
    return pa.RecordBatch.from_arrays([pa.FixedSizeListArray.from_arrays(child, rows.shape[1])], names=["emb"])


def _coords(array: pa.Array) -> np.ndarray:
    return np.asarray(array.to_pylist(), dtype=np.float64)


def test_output_equals_opentsne_transform(map_file: Path, embedding: Any) -> None:
    """The coordinates are ``embedding.transform`` on the same rows, as float32, under the processor's name."""
    new = clustered_rows(n_per_cluster=5, seed=1)
    out = _encoder(map_file).compute_features(_scalars(new), {})

    assert list(out) == ["xy"]
    assert out["xy"].type == pa.list_(pa.float32(), 2)
    expected = np.asarray(embedding.transform(new), dtype=np.float64)
    np.testing.assert_allclose(_coords(out["xy"]), expected, atol=1e-5)


def test_embedding_input_equals_scalar_columns(map_file: Path) -> None:
    """One Embedding column gives the same coordinates as the same values in scalar columns."""
    new = clustered_rows(n_per_cluster=5, seed=2)
    scalars = _encoder(map_file).compute_features(_scalars(new), {})["xy"]
    vectors = _encoder(map_file, ["emb"]).compute_features(_embedding_batch(new), {})["xy"]
    np.testing.assert_allclose(_coords(vectors), _coords(scalars), atol=1e-6)


@pytest.mark.parametrize("how", ["pickle", "joblib"])
def test_pickle_and_joblib_files_load(tmp_path: Path, embedding: Any, how: Any) -> None:
    """A ``pickle.dump`` and a ``joblib.dump`` of the map both load."""
    path = save_map(embedding, tmp_path / f"map.{how}", how=how)
    assert _encoder(path).map_width == 3


@pytest.mark.parametrize("neighbors", ["annoy", "exact"])
def test_width_of_annoy_and_exact_maps(tmp_path: Path, neighbors: Any) -> None:
    """The input width is read from the map's neighbor index, annoy or exact."""
    rows = clustered_rows(n_per_cluster=30, width=4)
    path = save_map(build_map(rows, neighbors=neighbors), tmp_path / "map.pkl")
    encoder = _encoder(path, ["emb"])
    assert (encoder.map_width, encoder.map_dims) == (4, 2)


def test_wrong_embedding_width_on_first_batch(map_file: Path) -> None:
    """An Embedding of another width than the map's fails on the first batch, with both widths."""
    encoder = _encoder(map_file, ["emb"])
    batch = _embedding_batch(clustered_rows(n_per_cluster=2, width=4))
    with pytest.raises(ValueError, match=r"\[xy\] the t-SNE map .* has width 3, but column 'emb' has width 4"):
        encoder.compute_features(batch, {})


@pytest.mark.parametrize(
    ("content", "match"),
    [
        (None, r"cannot load the t-SNE map .*FileNotFoundError"),
        (b"not a pickle", r"cannot load the t-SNE map"),
        ({"not": "a map"}, r"'.*map.pkl' holds a dict, not an openTSNE TSNEEmbedding"),
    ],
    ids=["missing", "corrupt", "dict"],
)
def test_unusable_file_names_the_installed_version(tmp_path: Path, content: Any, match: str) -> None:
    """A missing, corrupt or non-map file fails at startup, naming the installed openTSNE version."""
    path = tmp_path / "map.pkl"
    if isinstance(content, bytes):
        path.write_bytes(content)
    elif content is not None:
        path.write_bytes(pickle.dumps(content))
    with pytest.raises(ValueError, match=rf"\[xy\] {match}.*the installed openTSNE is {INSTALLED}"):
        _encoder(path)


def test_index_without_rows_is_refused(tmp_path: Path, rows: np.ndarray) -> None:
    """A map whose neighbor index has no ``data`` (e.g. hnswlib) says which maps are supported."""
    embedding = build_map(rows)
    del embedding.affinities.knn_index.data
    path = save_map(embedding, tmp_path / "map.pkl")
    with pytest.raises(ValueError, match=r"cannot read the input width .* neighbors='annoy' or 'exact'"):
        _encoder(path)


def test_reset_keeps_the_map(map_file: Path) -> None:
    """After ``reset``, the same rows give the same coordinates."""
    new = clustered_rows(n_per_cluster=3, seed=3)
    encoder = _encoder(map_file)
    first = _coords(encoder.compute_features(_scalars(new), {})["xy"])
    encoder.reset()
    np.testing.assert_allclose(_coords(encoder.compute_features(_scalars(new), {})["xy"]), first)
