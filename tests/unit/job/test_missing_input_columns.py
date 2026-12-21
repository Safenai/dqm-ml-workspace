"""What the job does with processor input columns missing from the data, for every processor.

A named input column in no loader's data stops the job at startup, whatever
the error policies. A named column some loaders lack: the processor skips
their selections, with a warning. A pattern or an ``exclude`` entry matching
no column: a warning; no column left to read: the job stops at startup.
"""

import io
import logging
from pathlib import Path
from typing import Any

from dqm_ml_job.cli import run
import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROWS = 4
COMPUTE = {"progress_bar": False}


def _png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (120, 60, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def data(tmp_path: Path) -> Path:
    """Two parts of a table with an image column ``image`` and a 2-wide embedding ``emb``, no ``photo`` column."""
    emb = pa.FixedSizeListArray.from_arrays(pa.array(np.arange(ROWS * 2, dtype=np.float32)), 2)
    path = tmp_path / "data.parquet"
    table = pa.table(
        {
            "id": range(ROWS),
            "part": ["p", "q"] * (ROWS // 2),
            "image": [_png()] * ROWS,
            "emb": emb,
        }
    )
    pq.write_table(table, path)
    return path


def _loader(data: Path) -> dict[str, Any]:
    return {
        "name": "d",
        "type": "parquet",
        "path": str(data),
        "id_column": "id",
        "split": {"by": "part", "values": ["p", "q"]},
    }


def _gap(column: str) -> dict[str, Any]:
    return {"name": "gap", "type": "domain_gap", "columns": {"input": [column]}, "distance": {"metric": "mmd_linear"}}


def _pca(column: str, width: int) -> dict[str, Any]:
    return {
        "name": "project",
        "type": "pca",
        "columns": {"input": [column]},
        "encoder": {"mean": [0.0] * width, "components": np.eye(width).tolist()},
    }


PROCESSORS = {
    "image_features": ("features", {"name": "visual", "type": "image_features", "features": ["luminosity"]}),
    "image_embedding": ("features", {"name": "embed", "type": "features_embeddings", "model": {"device": "cpu"}}),
    "pca": ("features", _pca("photo", 2)),
    "completeness": ("metrics", {"name": "complete", "type": "completeness"}),
    "domain_gap": ("gap", _gap("photo")),
}


@pytest.mark.parametrize("errors", [None, "silent_fail"], ids=["default", "silent_fail"])
@pytest.mark.parametrize("kind", sorted(PROCESSORS))
def test_column_in_no_loader_stops_at_startup(data: Path, tmp_path: Path, kind: str, errors: str | None) -> None:
    """A named column in no loader's data stops the job before any batch, naming the processor and the column.

    ``errors.default: silent_fail`` (so ``on_missing_column: silent_fail``) does not change it.
    """
    section, processor = PROCESSORS[kind]
    processor = {**processor, "columns": {"input": ["photo"]}}
    out = tmp_path / "out.parquet"
    config: dict[str, Any] = {
        "compute": COMPUTE,
        "dataloaders": {"loaders": [_loader(data)]},
        section: {"outputs": {"path": str(out)}, "processors": [processor]},
    }
    if errors:
        config["errors"] = {"default": errors}

    with pytest.raises(ValueError, match=rf"\[{processor['name']}\] input column 'photo' is in no loader's data"):
        run(config)
    assert not out.exists()


def test_error_lists_columns_and_closest_name(data: Path, tmp_path: Path) -> None:
    """The error lists the available columns and the closest name."""
    config = {
        "compute": COMPUTE,
        "dataloaders": {"loaders": [_loader(data)]},
        "gap": {"outputs": {"path": str(tmp_path / "gap.parquet")}, "processors": [_gap("embs")]},
    }

    with pytest.raises(ValueError, match=r"\(did you mean 'emb'\?\); available columns: id, part, image, emb"):
        run(config)


def _two_loaders(data: Path, tmp_path: Path) -> list[dict[str, Any]]:
    """The parquet loader (selections ``d_p``, ``d_q``) and a CSV table (selection ``table``) with ``id``, ``value``."""
    csv = tmp_path / "table.csv"
    csv.write_text("id,value\n10,1.0\n11,2.0\n")
    return [_loader(data), {"name": "table", "type": "csv", "path": str(csv), "id_column": "id"}]


SOME_LOADERS = {
    "image_features": ("features", {**PROCESSORS["image_features"][1], "columns": {"input": ["image"]}}),
    "pca": ("features", _pca("emb", 2)),
    "completeness": ("metrics", {"name": "complete", "type": "completeness", "columns": {"input": ["part"]}}),
    "domain_gap": ("gap", _gap("emb")),
}


@pytest.mark.parametrize("kind", sorted(SOME_LOADERS))
def test_column_in_one_loader_of_two_skips_the_other(
    data: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture, kind: str
) -> None:
    """A named column in one loader only: the job runs, the processor skips the other loader's selection."""
    section, processor = SOME_LOADERS[kind]
    out = tmp_path / ("features_{}-{}.parquet" if section == "features" else f"{section}.parquet")
    config = {
        "compute": COMPUTE,
        "dataloaders": {"loaders": _two_loaders(data, tmp_path)},
        section: {"outputs": {"path": str(out)}, "processors": [processor]},
    }

    with caplog.at_level(logging.WARNING):
        run(config)

    column = processor["columns"]["input"][0]
    name = processor["name"]
    assert (
        f"[{name}] input column '{column}' is not in the data of selection 'table' (loader 'table'): "
        f"{name} skips this selection"
    ) in caplog.text
    if section == "features":
        tables = {path.name: pq.read_table(path) for path in tmp_path.glob("features_*.parquet")}
        generated = {"image_features": "image_luminosity", "pca": "project"}[kind]
        with_feature = sorted(path for path, table in tables.items() if generated in table.column_names)
        assert with_feature == ["features_d_p-0.parquet", "features_d_q-0.parquet"]
    elif section == "metrics":
        rows = {row["selection"]: row for row in pq.read_table(out).to_pylist()}
        assert rows["d_p"]["completeness_overall"] == 1.0
        assert rows["table"]["completeness_overall"] is None
    else:
        pairs = [(r["selection_source"], r["selection_target"]) for r in pq.read_table(out).to_pylist()]
        assert pairs == [("d_p", "d_q")]


def test_processor_reading_a_skipped_feature_skips_too(
    data: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A gap reading the output of a features processor that skips a selection skips it as well."""
    out = tmp_path / "gap.parquet"
    config = {
        "compute": COMPUTE,
        "dataloaders": {"loaders": _two_loaders(data, tmp_path)},
        "features": {"outputs": {"path": str(tmp_path / "features_{}-{}.parquet")}, "processors": [_pca("emb", 2)]},
        "gap": {"outputs": {"path": str(out)}, "processors": [_gap("project")]},
    }

    with caplog.at_level(logging.WARNING):
        run(config)

    assert "[gap] input column 'project' is not in the data of selection 'table'" in caplog.text
    pairs = [(r["selection_source"], r["selection_target"]) for r in pq.read_table(out).to_pylist()]
    assert pairs == [("d_p", "d_q")]


def test_column_produced_by_another_processor_runs(data: Path, tmp_path: Path) -> None:
    """A gap input produced by a features processor (here a ``pca`` named ``project``) is no missing column."""
    out = tmp_path / "gap.parquet"
    project = {
        "name": "project",
        "type": "pca",
        "columns": {"input": ["emb"]},
        "encoder": {"mean": [0.0, 0.0], "components": [[1.0, 0.0], [0.0, 1.0]]},
    }
    config = {
        "compute": COMPUTE,
        "dataloaders": {"loaders": [_loader(data)]},
        "features": {"outputs": {"path": str(tmp_path / "features_{}-{}.parquet")}, "processors": [project]},
        "gap": {"outputs": {"path": str(out)}, "processors": [_gap("project")]},
    }

    run(config)
    assert out.exists()


def test_column_produced_from_a_pattern_runs(data: Path, tmp_path: Path) -> None:
    """A column produced from an input pattern (``ima*`` → ``image_luminosity``) is no missing column."""
    out = tmp_path / "features_{}-{}.parquet"
    visual = {**PROCESSORS["image_features"][1], "columns": {"input": ["ima*"]}}
    project = {
        "name": "project",
        "type": "pca",
        "columns": {"input": ["image_luminosity"]},
        "encoder": {"mean": [0.0], "components": [[1.0]]},
    }
    config = {
        "compute": COMPUTE,
        "dataloaders": {"loaders": [_loader(data)]},
        "features": {"outputs": {"path": str(out)}, "processors": [visual, project]},
    }

    run(config)
    assert "project" in pq.read_table(tmp_path / "features_d_p-0.parquet").column_names


def _completeness(tmp_path: Path, data: Path, columns: dict[str, Any]) -> dict[str, Any]:
    return {
        "compute": COMPUTE,
        "dataloaders": {"loaders": [_loader(data)]},
        "metrics": {
            "outputs": {"path": str(tmp_path / "metrics.parquet")},
            "processors": [{"name": "complete", "type": "completeness", "columns": columns}],
        },
    }


@pytest.mark.parametrize(
    ("columns", "message"),
    [
        ({"input": ["part", "photo*"]}, "[complete] columns.input pattern 'photo*' matches no column"),
        ({"input": ["pa*"], "exclude": ["photo"]}, "[complete] columns.exclude entry 'photo' matches no column"),
        ({"input": ["pa*"], "exclude": ["ph*"]}, "[complete] columns.exclude entry 'ph*' matches no column"),
    ],
    ids=["input_pattern", "exclude_name", "exclude_pattern"],
)
def test_pattern_matching_nothing_warns(
    data: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture, columns: dict[str, Any], message: str
) -> None:
    """A pattern or an ``exclude`` entry matching no column warns, naming the processor; the job runs."""
    with caplog.at_level(logging.WARNING):
        run(_completeness(tmp_path, data, columns))

    assert message in caplog.text
    assert pq.read_table(tmp_path / "metrics.parquet").column("completeness_part").to_pylist() == [1.0, 1.0]


NO_COLUMN_LEFT = {
    "image_features": ("features", {**PROCESSORS["image_features"][1], "columns": {"input": ["photo*"]}}),
    "completeness": ("metrics", {"name": "complete", "type": "completeness", "columns": {"input": ["photo*"]}}),
    "completeness_exclude": (
        "metrics",
        {"name": "complete", "type": "completeness", "columns": {"input": ["pa*"], "exclude": ["part"]}},
    ),
    "domain_gap": ("gap", _gap("photo*")),
}


@pytest.mark.parametrize("kind", sorted(NO_COLUMN_LEFT))
def test_no_column_left_stops_at_startup(data: Path, tmp_path: Path, kind: str) -> None:
    """Patterns leaving a processor with no column stop the job before any batch, naming the processor."""
    section, processor = NO_COLUMN_LEFT[kind]
    out = tmp_path / "out.parquet"
    config = {
        "compute": COMPUTE,
        "dataloaders": {"loaders": [_loader(data)]},
        section: {"outputs": {"path": str(out)}, "processors": [processor]},
    }

    with pytest.raises(ValueError, match=rf"\[{processor['name']}\] no column left to read \(columns\.input: "):
        run(config)
    assert not out.exists()
