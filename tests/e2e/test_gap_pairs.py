"""End-to-end tests of ``dataloaders.pairs``: which selection pairs the gap compares.

Runs the full job pipeline on ``pipeline_data`` (500 rows, ``source`` column
with three values) plus an ``embedding`` vector of brightness and sharpness,
split by source, producing three selections and, by default, three delta
pairs. ``dataloaders.pairs`` restricts the delta rows to the pairs of
selection names it lists (order-insensitive, with wildcards).
"""

from pathlib import Path
from typing import Any

from dqm_ml_job.cli import execute
import pyarrow.parquet as pq
import pytest
from tests.utils.vector_columns import with_vector
import yaml

_LOADER = {
    "name": "gapsrc",
    "type": "parquet",
    "path": None,  # resolved to gap_data at runtime
    "batch_size": 100,
    "split": {"by": "source", "values": ["studio", "outdoor", "zoo"]},
}

_COMPUTE = {"log_level": "info", "progress_bar": False, "threads": 4, "seed": 42}


@pytest.fixture(scope="module")
def gap_data(pipeline_data: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """``pipeline_data`` with an ``embedding`` column of brightness and sharpness."""
    path = tmp_path_factory.mktemp("gap_pairs") / "gap_pairs_data.parquet"
    pq.write_table(with_vector(pq.read_table(pipeline_data), ["brightness", "sharpness"], "embedding"), path)
    return path


_GAP_PROC = {
    "name": "domain_gap",
    "type": "domain_gap",
    "columns": {"input": ["embedding"]},
    "distance": {"metric": "mmd_linear"},
}

_ALL_PAIRS = {("gapsrc_studio", "gapsrc_outdoor"), ("gapsrc_studio", "gapsrc_zoo"), ("gapsrc_outdoor", "gapsrc_zoo")}


def _write_config(test_path: str, filename: str, config: dict[str, Any]) -> Path:
    """Write a job config to the generated-configs directory."""
    config_dir = Path(test_path) / "e2e" / "fixtures" / "config" / "generated"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / filename
    with config_path.open("w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    return config_path


def _read_delta_pairs(output_file: Path) -> set[tuple[str, str]]:
    """Return the (source, target) pairs of every delta row."""
    table = pq.read_table(output_file)
    df = table.to_pandas()
    return set(zip(df["selection_source"], df["selection_target"], strict=True))


def _run(test_path: str, output_path: Path, name: str, loaders: list[dict[str, Any]], pairs: Any = None) -> Path:
    """Run a gap job on ``loaders`` with optional pairs; return the delta file."""
    output_file = output_path / f"{name}.parquet"
    dataloaders: dict[str, Any] = {"loaders": loaders}
    if pairs is not None:
        dataloaders["pairs"] = pairs
    config = {
        "compute": _COMPUTE,
        "dataloaders": dataloaders,
        "gap": {"outputs": {"path": str(output_file)}, "processors": [_GAP_PROC]},
    }
    execute(["-p", str(_write_config(test_path, f"{name}.yaml", config))])
    return output_file


@pytest.mark.timeout(600)
def test_pairs_all_combinations_without_config(test_path: str, output_path: Path, gap_data: Path) -> None:
    """Without pairs, all three split-source pairs get a delta row."""
    output_file = _run(test_path, output_path, "pairs_none", [{**_LOADER, "path": str(gap_data)}])

    assert _read_delta_pairs(output_file) == _ALL_PAIRS


@pytest.mark.timeout(600)
@pytest.mark.parametrize("pair", [["gapsrc_studio", "gapsrc_outdoor"], ["gapsrc_outdoor", "gapsrc_studio"]])
def test_pairs_include_restricts_deltas(test_path: str, output_path: Path, gap_data: Path, pair: list[str]) -> None:
    """One included pair keeps only its delta row, in discovery order whatever the order written."""
    name = "pairs_include_" + "_".join(p.removeprefix("gapsrc_") for p in pair)
    output_file = _run(test_path, output_path, name, [{**_LOADER, "path": str(gap_data)}], {"include": [pair]})

    assert _read_delta_pairs(output_file) == {("gapsrc_studio", "gapsrc_outdoor")}


@pytest.mark.timeout(600)
def test_pairs_compare_loaders_without_split(test_path: str, output_path: Path, gap_data: Path) -> None:
    """Two loaders without split are selections named after the loaders, compared with each other."""
    loaders = [
        {"name": name, "type": "parquet", "path": str(gap_data), "filters": [{"column": "source", "values": [value]}]}
        for name, value in (("studio", "studio"), ("zoo", "zoo"))
    ]
    output_file = _run(test_path, output_path, "pairs_loaders", loaders, {"include": [["zoo", "studio"]]})

    assert _read_delta_pairs(output_file) == {("studio", "zoo")}


@pytest.mark.timeout(600)
def test_pairs_wildcard_with_exclude(test_path: str, output_path: Path, gap_data: Path) -> None:
    """A wildcard includes every pair among its matches; exclude removes one."""
    pairs = {"include": [["gapsrc_*"]], "exclude": [["gapsrc_zoo", "gapsrc_studio"]]}
    output_file = _run(test_path, output_path, "pairs_wildcard", [{**_LOADER, "path": str(gap_data)}], pairs)

    assert _read_delta_pairs(output_file) == {("gapsrc_studio", "gapsrc_outdoor"), ("gapsrc_outdoor", "gapsrc_zoo")}
