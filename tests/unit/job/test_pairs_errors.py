"""``dataloaders.pairs`` and selection names: the errors raised at startup.

Each case is a full job config run through the job entry. The cases that
pass validation read a small parquet; a metrics output that is never
written shows that no selection was processed.
"""

from pathlib import Path
from typing import Any

from dqm_ml_job.cli import run
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


def _job(data: str, out: str, pairs: Any = None, loaders: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    dataloaders: dict[str, Any] = {
        "loaders": loaders or [{"name": "src", "type": "parquet", "path": data, "split": {"by": "source"}}]
    }
    if pairs is not None:
        dataloaders["pairs"] = pairs
    return {
        "compute": {"progress_bar": False},
        "dataloaders": dataloaders,
        "metrics": {
            "outputs": {"path": out},
            "processors": [{"name": "completeness", "type": "completeness", "columns": {"input": ["x"]}}],
        },
    }


@pytest.fixture
def data(tmp_path: Path) -> Path:
    """A parquet split by ``source`` into ``src_a`` and ``src_b``."""
    path = tmp_path / "data.parquet"
    pq.write_table(pa.table({"source": ["a", "b", "a", "b"], "x": [1.0, 2.0, None, 4.0]}), path)
    return path


INVALID: dict[str, tuple[Any, str]] = {
    "three_names": ({"include": [["src_a", "src_b", "src_c"]]}, r"one or two selection names, got \['src_a'"),
    "empty_name": ({"include": [["src_a", ""]]}, r"selection names must be non-empty"),
    "empty_include": ({"include": []}, r"an empty list compares nothing"),
    "unknown_key": ({"pair": [["src_a", "src_b"]]}, r"pairs\.pair\s+Extra inputs are not permitted"),
}


@pytest.mark.parametrize("case", sorted(INVALID))
def test_invalid_pairs_rejected(case: str, tmp_path: Path) -> None:
    """Malformed pairs stop the job at validation."""
    pairs, message = INVALID[case]

    job = _job("does_not_exist.parquet", str(tmp_path / "out.parquet"), pairs)
    with pytest.raises(ValueError, match=message):
        run(job)


def test_gap_pairs_is_an_unknown_key(tmp_path: Path) -> None:
    """Pairs are set under ``dataloaders``, not under ``gap``."""
    config = _job("does_not_exist.parquet", str(tmp_path / "out.parquet"))
    config["gap"] = {"processors": [], "pairs": [["src_a", "src_b"]]}

    with pytest.raises(ValueError, match=r"gap\.pairs\s+Extra inputs are not permitted"):
        run(config)


def test_typo_in_a_pair_stops_before_any_selection(data: Path, tmp_path: Path) -> None:
    """A name that is not a selection stops the job, also without gap processors, before any data is processed."""
    out = tmp_path / "metrics.parquet"

    job = _job(str(data), str(out), {"include": [["src_a", "src_c"]]})
    with pytest.raises(ValueError, match=r"'src_c' is not a selection; selections are \['src_a', 'src_b'\]"):
        run(job)

    assert not out.exists()


def test_duplicate_selection_name_stops_before_computing(data: Path, tmp_path: Path) -> None:
    """A loader ``src`` split on ``a`` and a loader ``src_a`` give the same selection name."""
    out = tmp_path / "metrics.parquet"
    loaders = [
        {"name": "src", "type": "parquet", "path": str(data), "split": {"by": "source"}},
        {"name": "src_a", "type": "parquet", "path": str(data)},
    ]

    job = _job(str(data), str(out), loaders=loaders)
    with pytest.raises(ValueError, match=r"selection name 'src_a' is given by loaders \['src', 'src_a'\]"):
        run(job)

    assert not out.exists()


def test_pairs_without_gap_processors_run(data: Path, tmp_path: Path) -> None:
    """Valid pairs in a job without gap processors change nothing."""
    out = tmp_path / "metrics.parquet"

    run(_job(str(data), str(out), {"include": [["src_*"]]}))

    assert out.exists()
