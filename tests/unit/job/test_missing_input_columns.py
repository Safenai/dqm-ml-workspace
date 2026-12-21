"""What the job does with processor input columns missing from the data, for every processor.

A named input column in no loader's data stops the job at startup, whatever
the error policies. A named column some selections lack follows
``errors.tabular.on_missing_column``: ``fail_fast`` (the default) stops the
job naming the processor, the selection and the column; ``silent_fail``
computes without it, or gives no result for that selection when the
processor cannot, with one warning. A pattern or an ``exclude`` entry
matching no column: a warning; no column left to read: the job stops at
startup.
"""

import io
import logging
from pathlib import Path
from typing import Any

from dqm_ml_job.cli import run
from dqm_ml_job.dataloaders.pandas import PandasDataLoader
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


def _some_loaders_job(data: Path, tmp_path: Path, kind: str, errors: dict[str, Any] | None) -> dict[str, Any]:
    section, processor = SOME_LOADERS[kind]
    out = tmp_path / ("features_{}-{}.parquet" if section == "features" else f"{section}.parquet")
    config: dict[str, Any] = {
        "compute": COMPUTE,
        "dataloaders": {"loaders": _two_loaders(data, tmp_path)},
        section: {"outputs": {"path": str(out)}, "processors": [processor]},
    }
    if errors is not None:
        config["errors"] = errors
    return config


@pytest.mark.parametrize("kind", sorted(SOME_LOADERS))
def test_column_some_selections_lack_stops_by_default(data: Path, tmp_path: Path, kind: str) -> None:
    """``on_missing_column`` is ``fail_fast`` by default: the job stops before any batch, naming the selection."""
    _, processor = SOME_LOADERS[kind]

    with pytest.raises(
        ValueError,
        match=rf"\[{processor['name']}\] input column '{processor['columns']['input'][0]}' is not in the data of "
        r"selection 'table' \(loader 'table'\) \(errors\.tabular\.on_missing_column: fail_fast\)",
    ):
        run(_some_loaders_job(data, tmp_path, kind, None))
    assert [path.name for path in tmp_path.glob("*.parquet")] == [data.name]  # no output written


@pytest.mark.parametrize("kind", sorted(SOME_LOADERS))
def test_one_column_processor_gives_no_result_where_its_column_lacks(
    data: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture, kind: str
) -> None:
    """``silent_fail``, one named column the CSV lacks: no result for the CSV selection, one warning."""
    section, processor = SOME_LOADERS[kind]
    config = _some_loaders_job(data, tmp_path, kind, {"tabular": {"on_missing_column": "silent_fail"}})

    with caplog.at_level(logging.WARNING):
        run(config)

    column = processor["columns"]["input"][0]
    name = processor["name"]
    warning = (
        f"[{name}] input column '{column}' is not in the data of selection 'table' (loader 'table'): "
        "no result for this selection"
    )
    assert caplog.text.count(f"[{name}] input column") == 1
    assert warning in caplog.text
    if section == "features":
        tables = {path.name: pq.read_table(path) for path in tmp_path.glob("features_*.parquet")}
        generated = {"image_features": "image_luminosity", "pca": "project"}[kind]
        with_feature = sorted(path for path, table in tables.items() if generated in table.column_names)
        assert with_feature == ["features_d_p-0.parquet", "features_d_q-0.parquet"]
    elif section == "metrics":
        rows = {row["selection"]: row for row in pq.read_table(tmp_path / "metrics.parquet").to_pylist()}
        assert rows["d_p"]["completeness_overall"] == 1.0
        assert rows["table"]["completeness_overall"] is None
    else:
        out = pq.read_table(tmp_path / "gap.parquet").to_pylist()
        assert [(r["selection_source"], r["selection_target"]) for r in out] == [("d_p", "d_q")]


def test_per_column_processor_computes_the_columns_present(
    data: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """``silent_fail``: completeness computes the columns each selection has, nulls for the one it lacks."""
    out = tmp_path / "metrics.parquet"
    complete = {"name": "complete", "type": "completeness", "columns": {"input": ["part", "value"]}}
    config = {
        "compute": COMPUTE,
        "errors": {"tabular": {"on_missing_column": "silent_fail"}},
        "dataloaders": {"loaders": _two_loaders(data, tmp_path)},
        "metrics": {"outputs": {"path": str(out)}, "processors": [complete]},
    }

    with caplog.at_level(logging.WARNING):
        run(config)

    rows = {row["selection"]: row for row in pq.read_table(out).to_pylist()}
    assert (rows["d_p"]["completeness_part"], rows["d_p"]["completeness_value"]) == (1.0, None)
    assert (rows["table"]["completeness_part"], rows["table"]["completeness_value"]) == (None, 1.0)
    for selection, loader, column in [("d_p", "d", "value"), ("d_q", "d", "value"), ("table", "table", "part")]:
        assert (
            f"[complete] input column '{column}' is not in the data of selection '{selection}' (loader '{loader}'): "
            f"computed without it"
        ) in caplog.text
    assert caplog.text.count("[complete] input column") == 3


def test_processor_needing_all_its_columns_gives_no_result_there(
    data: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """``silent_fail``: a pca over two columns fails without one; no result there, the other processors run.

    The gap reading the pca output then lacks it on those selections and gives no result there too.
    """
    project = {
        "name": "project",
        "type": "pca",
        "columns": {"input": ["id", "value"]},
        "encoder": {"mean": [0.0, 0.0], "components": np.eye(2).tolist()},
    }
    complete = {"name": "complete", "type": "completeness", "columns": {"input": ["id"]}}
    config = {
        "compute": COMPUTE,
        "errors": {"tabular": {"on_missing_column": "silent_fail"}},
        "dataloaders": {"loaders": _two_loaders(data, tmp_path)},
        "features": {"outputs": {"path": str(tmp_path / "features_{}-{}.parquet")}, "processors": [project]},
        "metrics": {"outputs": {"path": str(tmp_path / "metrics.parquet")}, "processors": [complete]},
        "gap": {"outputs": {"path": str(tmp_path / "gap.parquet")}, "processors": [_gap("project")]},
    }

    with caplog.at_level(logging.WARNING):
        run(config)

    for selection in ("d_p", "d_q"):
        assert (
            f"[project] input column 'value' is not in the data of selection '{selection}' (loader 'd') and "
            "project cannot compute without it ("
        ) in caplog.text
        assert (
            f"[gap] input column 'project' is not in the data of selection '{selection}' (loader 'd'): "
            "no result for this selection"
        ) in caplog.text
    assert caplog.text.count("[project] input column") == 2
    assert "project" in pq.read_table(tmp_path / "features_table-0.parquet").column_names
    assert "project" not in pq.read_table(tmp_path / "features_d_p-0.parquet").column_names
    rows = {row["selection"]: row for row in pq.read_table(tmp_path / "metrics.parquet").to_pylist()}
    assert {selection: row["completeness_id"] for selection, row in rows.items()} == {
        "d_p": 1.0,
        "d_q": 1.0,
        "table": 1.0,
    }
    assert not (tmp_path / "gap.parquet").exists()  # no pair has the pca output on both sides


def _unreported_csv(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the CSV loader not report the columns of its data, like a third-party loader."""
    get_selections = PandasDataLoader.get_selections

    def unreported(loader: PandasDataLoader) -> list[Any]:
        selections = get_selections(loader)
        loader.data_columns = None
        return selections

    monkeypatch.setattr(PandasDataLoader, "get_selections", unreported)


def test_loader_reporting_its_columns_is_checked_at_startup(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Next to a loader that does not report its columns, the one that does is still checked before any batch."""
    _unreported_csv(monkeypatch)
    config = {
        "compute": COMPUTE,
        "dataloaders": {"loaders": list(reversed(_two_loaders(data, tmp_path)))},
        "features": {"outputs": {"path": str(tmp_path / "features_{}-{}.parquet")}, "processors": [_pca("value", 1)]},
    }

    with pytest.raises(ValueError, match=r"\[project\] input column 'value' is not in the data of selection 'd_p'"):
        run(config)
    assert not (tmp_path / "features_table-0.parquet").exists()  # stopped before the CSV selection, read first


def test_loader_not_reporting_its_columns_is_checked_on_its_first_batch(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The selections of a loader that does not report its columns follow the same policy, on their first batch."""
    _unreported_csv(monkeypatch)
    out = tmp_path / "features_{}-{}.parquet"
    visual = SOME_LOADERS["image_features"][1]
    config: dict[str, Any] = {
        "compute": COMPUTE,
        "dataloaders": {"loaders": _two_loaders(data, tmp_path)},
        "features": {"outputs": {"path": str(out)}, "processors": [visual]},
    }

    with pytest.raises(ValueError, match=r"\[visual\] input column 'image' is not in the data of selection 'table'"):
        run(config)
    assert (tmp_path / "features_d_q-0.parquet").exists()  # found while reading the CSV, after the parquet ones

    config["errors"] = {"tabular": {"on_missing_column": "silent_fail"}}
    with caplog.at_level(logging.WARNING):
        run(config)
    assert (
        "[visual] input column 'image' is not in the data of selection 'table' (loader 'table'): "
        "no result for this selection"
    ) in caplog.text


@pytest.mark.parametrize(
    ("root", "section", "interface", "fails"),
    [
        ({}, "features", {"tabular": {"on_missing_column": "silent_fail"}}, False),
        ({"default": "silent_fail"}, "features", {"tabular": {"on_missing_column": "fail_fast"}}, True),
        ({"default": "silent_fail"}, "gap", {"default": "fail_fast"}, True),
        ({}, "gap", {"tabular": {"on_missing_column": "silent_fail"}}, False),
    ],
    ids=["features_policy", "features_policy_over_root_default", "gap_default", "gap_policy"],
)
def test_interface_policy_overrides_the_root(
    data: Path,
    tmp_path: Path,
    root: dict[str, Any],
    section: str,
    interface: dict[str, Any],
    fails: bool,
) -> None:
    """``on_missing_column`` or ``default`` written in an interface block wins over the root, for that interface."""
    kind = "image_features" if section == "features" else "domain_gap"
    config = _some_loaders_job(data, tmp_path, kind, root)
    config[section]["errors"] = interface

    if fails:
        with pytest.raises(ValueError, match=r"is not in the data of selection 'table'"):
            run(config)
    else:
        run(config)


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
