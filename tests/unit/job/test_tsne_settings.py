"""What the ``tsne`` encoder settings do in a job, and the errors it raises.

A small openTSNE map is built and pickled in the test's folder; the job
places parquet rows on it.

- Behaviour: scalar columns and one Embedding column give the same
  coordinates; a ``transform`` setting moves the placed rows; every row is
  placed, the rows the map was built on included.
- Startup errors: a map width different from the number of inputs, the
  removed keys, a wildcard input.
- First-batch errors: an Embedding of the wrong width; a null, NaN or
  infinite value.
"""

from pathlib import Path
from typing import Any

from dqm_ml_job.cli import run
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tests.utils.tsne_maps import (
    COLUMNS,
    build_map,
    clustered_rows,
    read_coordinates,
    save_map,
    tsne_config,
    write_rows,
)


@pytest.fixture(scope="module")
def setup(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, np.ndarray, Any]:
    """Data (the map's rows and new rows), the map file, the map's rows and the map."""
    folder = tmp_path_factory.mktemp("tsne_settings")
    rows = clustered_rows()
    embedding = build_map(rows)
    map_file = save_map(embedding, folder / "map.pkl")
    data = write_rows(folder / "data.parquet", np.vstack([rows, clustered_rows(n_per_cluster=5, seed=7)]))
    return data, map_file, rows, embedding


def _place(data: Path, out: Path, map_file: Path, inputs: list[str] | None = None, **extra: Any) -> np.ndarray:
    encoder = {"columns": {"input": inputs or COLUMNS}, "encoder": {"path": str(map_file)}, **extra}
    run(tsne_config(data, out, encoder))
    return read_coordinates(out)


def test_scalar_columns_and_embedding_agree(setup: tuple[Path, Path, np.ndarray, Any], tmp_path: Path) -> None:
    """Three scalar columns and the same values as one Embedding column land at the same place."""
    data, map_file, _, _ = setup
    scalars = _place(data, tmp_path / "scalars", map_file)
    vectors = _place(data, tmp_path / "emb", map_file, ["emb"])
    np.testing.assert_allclose(vectors, scalars, atol=1e-6)


@pytest.mark.parametrize(
    "setting",
    [{"perplexity": 15.0}, {"k": 5}, {"n_iter": 20}, {"learning_rate": 1.0}, {"early_exaggeration_iter": 50}],
    ids=["perplexity", "k", "n_iter", "learning_rate", "early_exaggeration_iter"],
)
def test_transform_setting_moves_the_rows(
    setup: tuple[Path, Path, np.ndarray, Any], tmp_path: Path, setting: dict[str, Any]
) -> None:
    """Same map and rows, one ``transform`` setting changed: the coordinates differ.

    Both runs stop after 10 iterations: with openTSNE's 250, the placement of
    these well-separated clusters converges whatever ``k`` or
    ``early_exaggeration_iter``.
    """
    data, map_file, _, _ = setup
    short = {"n_iter": 10}
    default = _place(data, tmp_path / "default", map_file, transform=short)
    changed = _place(data, tmp_path / "changed", map_file, transform={**short, **setting})
    assert not np.allclose(changed, default)


def test_every_row_is_placed(setup: tuple[Path, Path, np.ndarray, Any], tmp_path: Path) -> None:
    """Every row gets finite coordinates; the map's own rows land near, not at, their original position."""
    data, map_file, rows, embedding = setup
    placed = _place(data, tmp_path / "out", map_file)

    assert placed.shape == (len(rows) + 10, 2)
    assert np.isfinite(placed).all()
    original = np.asarray(embedding)
    own = placed[: len(rows)]
    assert not np.allclose(own, original)
    spread = np.ptp(original, axis=0).max()
    assert np.median(np.linalg.norm(own - original, axis=1)) < 0.1 * spread


def _startup_cases(map_file: Path) -> list[tuple[dict[str, Any], str]]:
    encoder = {"encoder": {"path": str(map_file)}}
    return [
        ({"columns": {"input": ["x0", "x1"]}, **encoder}, r"has width 3, but there are 2 input columns \['x0', 'x1'\]"),
        ({"columns": {"input": ["x*"]}, **encoder}, r"columns.input \['x\*'\] is a pattern"),
        ({"columns": {"input": COLUMNS}, "fit": {"path": "m.parquet"}}, r"'fit' was removed"),
        ({"columns": {"input": COLUMNS}, "match_ids": True, **encoder}, r"'match_ids' was removed"),
        ({"columns": {"input": COLUMNS}, "novelty_distance": True, **encoder}, r"'novelty_distance' was removed"),
        ({"columns": {"input": COLUMNS}, "embedding": {"output_name": "z"}, **encoder}, r"'embedding' was removed"),
        ({"columns": {"input": COLUMNS}, "encoder": {}}, r"encoder.path"),
    ]


@pytest.mark.parametrize(
    "case", range(7), ids=["width", "wildcard", "fit", "match_ids", "novelty_distance", "embedding", "no_path"]
)
def test_startup_errors(setup: tuple[Path, Path, np.ndarray, Any], tmp_path: Path, case: int) -> None:
    """Each bad setting stops the job before the first batch, naming the processor."""
    data, map_file, _, _ = setup
    encoder, match = _startup_cases(map_file)[case]
    with pytest.raises(ValueError, match=match):
        run(tsne_config(data, tmp_path, encoder))
    assert not list(tmp_path.glob("features_*.parquet"))


def test_wrong_embedding_width(setup: tuple[Path, Path, np.ndarray, Any], tmp_path: Path) -> None:
    """An Embedding of another width than the map's fails on the first batch, with both widths."""
    _, map_file, _, _ = setup
    data = write_rows(tmp_path / "wide.parquet", clustered_rows(n_per_cluster=4, width=4))
    with pytest.raises(ValueError, match=r"\[xy\] the t-SNE map .* has width 3, but column 'emb' has width 4"):
        _place(data, tmp_path / "out", map_file, ["emb"])


@pytest.mark.parametrize(
    ("value", "kind"), [(None, "a null"), (float("nan"), "NaN"), (float("inf"), "an infinite value")]
)
def test_bad_value_in_an_input_column(
    setup: tuple[Path, Path, np.ndarray, Any], tmp_path: Path, value: float | None, kind: str
) -> None:
    """A null, NaN or inf stops the job, naming the column, the row and the count."""
    _, map_file, _, _ = setup
    rows = clustered_rows(n_per_cluster=4)
    columns = {c: pa.array(rows[:, i].tolist()) for i, c in enumerate(COLUMNS)}
    x1 = rows[:, 1].tolist()
    x1[2] = value
    columns["x1"] = pa.array(x1, type=pa.float64())
    data = tmp_path / "bad.parquet"
    pq.write_table(pa.table({**columns, "row": np.arange(len(rows))}), data)
    with pytest.raises(
        ValueError, match=rf"column 'x1' has 1 row\(s\) with .*first at row 2 .*: {kind}.*fill or filter"
    ):
        _place(data, tmp_path / "out", map_file)
