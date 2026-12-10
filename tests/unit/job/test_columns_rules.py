"""``columns`` keys a processor cannot honour stop the job at startup.

- ``prefix`` / ``suffix`` name the outputs of the two image processors;
  elsewhere they are rejected.
- ``domain_gap`` compares one embedding column, except ``cmd`` which
  compares several.
- The image processors need ``input``: the columns holding the images.
- ``cmd`` ``feature_weights`` weight columns written by name, not patterns.
"""

from pathlib import Path
from typing import Any

from dqm_ml_job.cli import run
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tests.utils.images import jpeg_bytes
from tests.utils.seeds import get_test_seed

ROWS = 40
IMAGE_PROCESSORS: dict[str, dict[str, Any]] = {
    "image_features": {"type": "image_features", "features": ["luminosity"]},
    "features_embeddings": {
        "type": "features_embeddings",
        "model": {"arch": "resnet18", "device": "cpu"},
        "infer": {"batch_size": 20, "width": 32, "height": 32},
    },
}


@pytest.fixture
def data(tmp_path: Path) -> Path:
    """Images, numbers and two 4-wide vectors; ``vec_b`` is shifted in part ``q``, ``vec_a`` is not."""
    rng = np.random.default_rng(get_test_seed())
    shift = np.repeat([0.0, 1.5], ROWS // 2)[:, None]
    vectors = {
        name: pa.FixedSizeListArray.from_arrays(
            pa.array((rng.normal(0.0, 1.0, (ROWS, 4)) + s).ravel().astype(np.float32)), 4
        )
        for name, s in (("vec_a", 0.0), ("vec_b", shift))
    }
    path = tmp_path / "data.parquet"
    table = pa.table(
        {
            "id": list(range(ROWS)),
            "part": ["p"] * (ROWS // 2) + ["q"] * (ROWS // 2),
            "image_bytes": pa.array([jpeg_bytes(seed=r, size=16) for r in range(ROWS)]),
            "x": rng.normal(0, 1, ROWS),
            **vectors,
        }
    )
    pq.write_table(table, path)
    return path


def _job(data: Path, out: Path, section: str, processor: dict[str, Any]) -> dict[str, Any]:
    loader = {"name": "d", "type": "parquet", "path": str(data), "id_column": "id"}
    if section == "gap":
        loader["split"] = {"by": "part", "values": ["p", "q"]}
    return {
        "compute": {"progress_bar": False, "seed": 42},
        "dataloaders": {"loaders": [loader]},
        section: {"outputs": {"path": str(out)}, "processors": [{"name": "proc", **processor}]},
    }


@pytest.mark.parametrize(
    ("section", "processor"),
    [
        ("features", {"type": "pca", "encoder": {"mean": [0.0], "components": [[1.0]]}}),
        ("metrics", {"type": "completeness"}),
    ],
    ids=["pca", "completeness"],
)
@pytest.mark.parametrize("affix", ["prefix", "suffix"])
def test_affix_rejected_where_ignored(
    data: Path, tmp_path: Path, section: str, processor: dict[str, Any], affix: str
) -> None:
    """``prefix`` / ``suffix`` on a processor that does not name its outputs after its inputs: error naming it."""
    config = _job(data, tmp_path / "out.parquet", section, {**processor, "columns": {"input": ["x"], affix: "p_"}})

    with pytest.raises(ValueError, match=rf"\[proc\].*{affix}"):
        run(config)


@pytest.mark.parametrize("processor", list(IMAGE_PROCESSORS))
def test_affixes_name_the_image_outputs(data: Path, tmp_path: Path, processor: str) -> None:
    """On the image processors, ``prefix`` and ``suffix`` wrap every output column name."""
    out = tmp_path / "features.parquet"
    columns = {"input": ["image_bytes"], "prefix": "p_", "suffix": "_s"}
    run(_job(data, out, "features", {**IMAGE_PROCESSORS[processor], "columns": columns}))

    produced = [c for c in pq.read_table(out).column_names if c not in ("id", "selection", "part", "x")]
    produced = [c for c in produced if not c.startswith(("image_bytes", "vec_"))]
    assert produced
    assert all(c.startswith("p_image_bytes_") and c.endswith("_s") for c in produced), produced


def test_domain_gap_one_column_metric_rejects_two_inputs(data: Path, tmp_path: Path) -> None:
    """``mmd_linear`` with two inputs: error pointing to one processor per embedding."""
    processor = {"type": "domain_gap", "columns": {"input": ["vec_a", "vec_b"]}, "distance": {"metric": "mmd_linear"}}

    job = _job(data, tmp_path / "delta.parquet", "gap", processor)
    with pytest.raises(ValueError, match=r"\[proc\].*one domain_gap processor per embedding"):
        run(job)


def test_cmd_accepts_several_inputs(data: Path, tmp_path: Path) -> None:
    """``cmd`` compares several embedding columns."""
    out = tmp_path / "delta.parquet"
    processor = {"type": "domain_gap", "columns": {"input": ["vec_a", "vec_b"]}, "distance": {"metric": "cmd"}}

    run(_job(data, out, "gap", processor))

    assert pq.read_table(out).num_rows == 1


@pytest.mark.parametrize("processor", list(IMAGE_PROCESSORS))
@pytest.mark.parametrize("columns", [None, {"input": []}], ids=["no_columns", "empty_input"])
def test_image_processors_need_input(
    data: Path, tmp_path: Path, processor: str, columns: dict[str, Any] | None
) -> None:
    """Without ``input`` the image processors do not guess the image column: error."""
    settings = dict(IMAGE_PROCESSORS[processor])
    if columns is not None:
        settings["columns"] = columns

    job = _job(data, tmp_path / "features.parquet", "features", settings)
    with pytest.raises(ValueError, match=r"\[proc\] columns.input is required"):
        run(job)


def test_feature_weights_rejected_with_a_pattern(data: Path, tmp_path: Path) -> None:
    """``cmd`` with ``input: ["vec_*"]`` and ``feature_weights``: error asking to list the columns."""
    processor = {
        "type": "domain_gap",
        "columns": {"input": ["vec_*"]},
        "distance": {"metric": "cmd", "feature_weights": [2.0]},
    }

    job = _job(data, tmp_path / "delta.parquet", "gap", processor)
    with pytest.raises(ValueError, match=r"\[proc\] .*feature_weights.*list the columns"):
        run(job)


def test_feature_weights_change_the_score(data: Path, tmp_path: Path) -> None:
    """With the columns listed, weighting the shifted column more raises the ``cmd`` score."""
    scores = []
    for weights in ([1.0, 1.0], [1.0, 5.0]):
        out = tmp_path / f"delta_{weights[1]}.parquet"
        processor = {
            "type": "domain_gap",
            "columns": {"input": ["vec_a", "vec_b"]},
            "distance": {"metric": "cmd", "feature_weights": weights},
        }
        run(_job(data, out, "gap", processor))
        table = pq.read_table(out)
        scores.append(table.column(next(c for c in table.column_names if c.endswith("cmd")))[0].as_py())

    assert scores[1] > scores[0]
