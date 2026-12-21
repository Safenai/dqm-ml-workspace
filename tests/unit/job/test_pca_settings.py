"""What the ``pca`` encoder settings do in a job, and the errors they raise.

- ``encoder.scale`` divides the centred columns before the projection;
  ``encoder.whiten`` gives each component unit variance on the data the
  parameters were computed from.
- Startup errors: a missing ``mean``; a ``mean``, ``scale`` or
  ``components`` row of the wrong length; ``scale`` <= 0; ``whiten``
  without ``explained_variance`` and the reverse; a pattern input; the
  removed keys.
- Batch errors: a null, NaN or infinite value in an input column; an
  Embedding mixed with scalar columns; a ``mean`` longer than the scalar
  columns.
- On a time Series loader: the channels of each Sample concatenated
  channel-major, for Windows and for whole Series of one length; whole
  Series of different lengths stop the job, naming two Series.
"""

from pathlib import Path
from typing import Any

from dqm_ml_job.cli import run
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tests.utils.seeds import get_test_seed
from tests.utils.series import features, series_block, series_job, steps_table, write_steps
from tests.utils.vector_columns import vector_array

COMPUTE = {"progress_bar": False, "seed": 42}
COLUMNS = ["a", "b", "c"]
MEAN = [1.0, 2.0, 3.0]
COMPONENTS = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]


@pytest.fixture(scope="module")
def rows() -> np.ndarray:
    """Correlated rows of width 3."""
    rng = np.random.default_rng(get_test_seed())
    latent = rng.normal(size=(200, 3)) * np.array([3.0, 1.0, 0.2])
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return latent @ rotation.T + np.array(MEAN)


@pytest.fixture(scope="module")
def data(rows: np.ndarray, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The rows as columns ``a``, ``b``, ``c``, also stacked as the Embedding ``emb``, and a text column."""
    path = tmp_path_factory.mktemp("pca") / "data.parquet"
    columns = {name: rows[:, i] for i, name in enumerate(COLUMNS)}
    table = pa.table({**columns, "emb": vector_array([rows[:, i] for i in range(3)]), "label": ["x"] * len(rows)})
    pq.write_table(table, path)
    return path


def _job(
    data: Path, out: Path, encoder: dict[str, Any], inputs: list[str] | None = None, **extra: Any
) -> dict[str, Any]:
    processor = {"name": "project", "type": "pca", "columns": {"input": inputs or COLUMNS}, "encoder": encoder, **extra}
    return {
        "compute": COMPUTE,
        "dataloaders": {"loaders": [{"name": "d", "type": "parquet", "path": str(data), "batch_size": 64}]},
        "features": {"outputs": {"path": str(out / "features_{}-{}.parquet")}, "processors": [processor]},
    }


def _projected(out: Path) -> np.ndarray:
    values = [row["project"] for f in sorted(out.glob("*.parquet")) for row in pq.read_table(f).to_pylist()]
    return np.asarray(values, dtype=np.float64)


def test_scale_divides_the_centred_columns(data: Path, rows: np.ndarray, tmp_path: Path) -> None:
    """``scale: [2, 4, 1]`` gives ``((x - mean) / scale) @ components.T``; without it, ``(x - mean) @ components.T``."""
    plain = {"mean": MEAN, "components": COMPONENTS}
    run(_job(data, tmp_path / "plain", plain))
    run(_job(data, tmp_path / "scaled", {**plain, "scale": [2.0, 4.0, 1.0]}))

    centred = rows - np.array(MEAN)
    np.testing.assert_allclose(_projected(tmp_path / "plain"), centred[:, :2], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(_projected(tmp_path / "scaled"), centred[:, :2] / [2.0, 4.0], rtol=1e-5, atol=1e-5)


def test_whiten_gives_unit_variance(data: Path, rows: np.ndarray, tmp_path: Path) -> None:
    """Parameters computed from the data, ``whiten: true``: each component has variance 1 on that data."""
    mean = rows.mean(axis=0)
    _, singular, vt = np.linalg.svd(rows - mean, full_matrices=False)
    variance = singular**2 / (len(rows) - 1)
    encoder = {"mean": mean.tolist(), "components": vt[:2].tolist()}
    run(_job(data, tmp_path / "raw", encoder))
    run(_job(data, tmp_path / "white", {**encoder, "whiten": True, "explained_variance": variance[:2].tolist()}))

    np.testing.assert_allclose(_projected(tmp_path / "white").var(axis=0, ddof=1), [1.0, 1.0], rtol=1e-4)
    assert _projected(tmp_path / "raw").var(axis=0, ddof=1)[0] > 2.0


def test_embedding_input(data: Path, tmp_path: Path) -> None:
    """One Embedding column gives the projection of the same values as the three scalar columns."""
    encoder = {"mean": MEAN, "components": COMPONENTS}
    run(_job(data, tmp_path / "columns", encoder))
    run(_job(data, tmp_path / "embedding", encoder, ["emb"]))

    # ``emb`` holds the values as float32.
    np.testing.assert_allclose(_projected(tmp_path / "embedding"), _projected(tmp_path / "columns"), atol=1e-5)


@pytest.mark.parametrize(
    ("encoder", "extra", "inputs", "match"),
    [
        ({"components": COMPONENTS}, {}, None, r"encoder.mean\n.*Field required"),
        (
            {"mean": [1.0, 2.0], "components": COMPONENTS},
            {},
            None,
            r"\[project\] encoder.mean has 2 values.*3 input columns \['a', 'b', 'c'\]",
        ),
        (
            {"mean": MEAN, "components": [[1.0, 0.0, 0.0], [0.0, 1.0]]},
            {},
            None,
            r"\[project\] encoder.components row 1 has 2 values, expected 3",
        ),
        (
            {"mean": MEAN, "scale": [1.0, 1.0], "components": COMPONENTS},
            {},
            None,
            r"\[project\] encoder.scale has 2 values, expected 3",
        ),
        (
            {"mean": MEAN, "scale": [1.0, 0.0, 1.0], "components": COMPONENTS},
            {},
            None,
            r"\[project\] encoder.scale must be > 0",
        ),
        (
            {"mean": MEAN, "components": [[1.0, float("nan"), 0.0]]},
            {},
            None,
            r"\[project\] encoder.components holds a non-finite value",
        ),
        (
            {"mean": MEAN, "components": COMPONENTS, "whiten": True},
            {},
            None,
            r"\[project\] whiten: true needs encoder.explained_variance",
        ),
        (
            {"mean": MEAN, "components": COMPONENTS, "whiten": True, "explained_variance": [1.0]},
            {},
            None,
            r"explained_variance has 1 values, expected 2",
        ),
        (
            {"mean": MEAN, "components": COMPONENTS, "whiten": True, "explained_variance": [1.0, 0.0]},
            {},
            None,
            r"explained_variance must be > 0",
        ),
        (
            {"mean": MEAN, "components": COMPONENTS, "explained_variance": [1.0, 1.0]},
            {},
            None,
            r"\[project\] encoder.explained_variance is only used with whiten: true",
        ),
        ({"mean": MEAN, "components": COMPONENTS}, {}, ["*"], r"\[project\] columns.input \['\*'\] is a pattern"),
        (
            {"mean": MEAN, "components": COMPONENTS},
            {"n_components": 2},
            None,
            r"\[project\] 'n_components' was removed",
        ),
        (
            {"mean": MEAN, "components": COMPONENTS},
            {"fit": {"path": "x.parquet"}},
            None,
            r"\[project\] 'fit' was removed",
        ),
        (
            {"mean": MEAN, "components": COMPONENTS},
            {"embedding": {"output_name": "x"}},
            None,
            r"\[project\] 'embedding' was removed",
        ),
        ({"mean": MEAN, "components": COMPONENTS}, {"residual": True}, None, r"\[project\] 'residual' was removed"),
        (
            {"mean": MEAN, "components": COMPONENTS},
            {"whiten": True},
            None,
            r"\[project\] 'whiten' was removed: set encoder.whiten",
        ),
    ],
    ids=[
        "no-mean",
        "mean-length",
        "components-row",
        "scale-length",
        "scale-zero",
        "not-finite",
        "whiten-alone",
        "variance-length",
        "variance-zero",
        "variance-alone",
        "pattern",
        "n_components",
        "fit",
        "embedding",
        "residual",
        "top-level-whiten",
    ],
)
def test_startup_errors(
    data: Path, tmp_path: Path, encoder: dict[str, Any], extra: dict[str, Any], inputs: list[str] | None, match: str
) -> None:
    """Each bad setting stops the job before any batch is read, with a message naming it."""
    job = _job(data, tmp_path, encoder, inputs, **extra)
    with pytest.raises(ValueError, match=match):
        run(job)


@pytest.mark.parametrize(
    ("value", "kind"),
    [(None, "a null"), (float("nan"), "NaN"), (float("inf"), "an infinite value")],
    ids=["null", "nan", "inf"],
)
def test_bad_value_in_an_input_column(tmp_path: Path, value: float | None, kind: str) -> None:
    """A null, NaN or inf in one input stops the job: the column, the first row, the count, "fill or filter"."""
    path = tmp_path / "bad.parquet"
    b = [0.0, 1.0, value, 3.0, value]
    pq.write_table(pa.table({"a": [0.0] * 5, "b": pa.array(b, type=pa.float64()), "c": [0.0] * 5}), path)

    job = _job(path, tmp_path / "out", {"mean": MEAN, "components": COMPONENTS})
    with pytest.raises(
        ValueError, match=rf"column 'b' has 2 row\(s\).*first at row 2 of the batch: {kind}.*fill or filter"
    ):
        run(job)


def test_embedding_among_several_inputs(data: Path, tmp_path: Path) -> None:
    """An Embedding with scalar columns stops the job on the first batch, naming both."""
    encoder = {"mean": [0.0, 0.0, 0.0, 0.0], "components": [[1.0, 0.0, 0.0, 0.0]]}

    job = _job(data, tmp_path, encoder, ["a", "emb"])
    with pytest.raises(ValueError, match=r"\[project\] column 'emb' is an Embedding and column 'a' a scalar column"):
        run(job)


def test_mean_longer_than_the_scalar_columns(data: Path, tmp_path: Path) -> None:
    """A ``mean`` with more values than scalar columns stops the job on the first batch, giving both widths."""
    encoder = {"mean": [0.0, 0.0, 0.0, 0.0], "components": [[1.0, 0.0, 0.0, 0.0]]}

    job = _job(data, tmp_path, encoder, COLUMNS)
    with pytest.raises(ValueError, match=r"columns \['a', 'b', 'c'\] have together width 3, but encoder.mean has 4"):
        run(job)


def _series_job(tmp_path: Path, lengths: dict[str, int], width: int, **series: Any) -> dict[str, Any]:
    """``pca`` with identity components on channels ``x`` and ``y`` of a series loader."""
    data = write_steps(tmp_path / "steps.parquet", steps_table(lengths))
    config = series_job(data, tmp_path, series_block(**series))
    encoder = {"mean": [0.0] * width, "components": np.eye(width).tolist()}
    config["features"]["processors"] = [
        {"name": "project", "type": "pca", "columns": {"input": ["x", "y"]}, "encoder": encoder}
    ]
    return config


def _channel_major(table: pa.Table) -> np.ndarray:
    """The steps of ``x``, then of ``y``, of each Sample of the features output."""
    return np.hstack([np.asarray(table.column(name).to_pylist(), dtype=np.float64) for name in ("x", "y")])


@pytest.mark.parametrize("sample", ["window", "series"])
def test_series_channels_concatenated_channel_major(tmp_path: Path, sample: str) -> None:
    """Each Sample is all the steps of ``x``, then of ``y``: Windows, or whole Series of one length."""
    lengths = {"a": 8, "b": 4} if sample == "window" else {"a": 4, "b": 4}
    run(_series_job(tmp_path, lengths, 8, read_window=4, sample=sample))

    out = features(tmp_path)
    assert out.num_rows == (3 if sample == "window" else 2)
    assert out.schema.field("project").type == pa.list_(pa.float32(), 8)
    projected = np.asarray(out.column("project").combine_chunks().values.to_numpy()).reshape(out.num_rows, 8)
    np.testing.assert_allclose(projected, _channel_major(out), rtol=1e-6)
    np.testing.assert_array_equal(projected[0, 4:], [0.0, 1.0, 2.0, 3.0])  # y is the timestep


def test_whole_series_of_different_lengths(tmp_path: Path) -> None:
    """Whole Series of different lengths stop the job, naming two Series and the way out."""
    job = _series_job(tmp_path, {"a": 4, "b": 5, "c": 4}, 8, read_window=32, sample="series")

    match = r"\[project\] column 'x' holds lists of different lengths: 'a' has 4 values, 'b' has 5.*time-normalise"
    with pytest.raises(ValueError, match=match) as info:
        run(job)
    assert "sample: window" in str(info.value)


def test_text_input(data: Path, tmp_path: Path) -> None:
    """A text column stops the job, naming the column and its type."""
    job = _job(data, tmp_path, {"mean": [0.0], "components": [[1.0]]}, ["label"])
    with pytest.raises(ValueError, match=r"column 'label' has Arrow type string"):
        run(job)
