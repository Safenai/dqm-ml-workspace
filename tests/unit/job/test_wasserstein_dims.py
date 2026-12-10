"""``wasserstein_1d`` histograms the first ``summary.histogram.dims`` dimensions, or all of them if fewer.

- An embedding narrower than ``dims`` (default 64) gets a score over all
  its dimensions; the number of dimensions used is written with it.
- ``dims`` set explicitly above the width: one warning, at the first batch.
- Source and target of different widths: an error giving both.
"""

import logging
from pathlib import Path
import re
from typing import Any

from dqm_ml_job.cli import run
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tests.utils.seeds import get_test_seed

ROWS = 200


def _write(path: Path, width: int, shift: float, seed_offset: int = 0) -> Path:
    rng = np.random.default_rng(get_test_seed() + seed_offset)
    values = np.concatenate([rng.normal(0, 1, (ROWS // 2, width)), rng.normal(shift, 1, (ROWS // 2, width))])
    emb = pa.FixedSizeListArray.from_arrays(pa.array(values.ravel().astype(np.float32)), width)
    part = ["p"] * (ROWS // 2) + ["q"] * (ROWS // 2)
    pq.write_table(pa.table({"id": list(range(ROWS)), "part": part, "emb": emb}), path)
    return path


def _job(loaders: list[dict[str, Any]], out: Path, histogram: dict[str, Any] | None = None) -> dict[str, Any]:
    processor: dict[str, Any] = {
        "name": "gap",
        "type": "domain_gap",
        "columns": {"input": ["emb"]},
        "distance": {"metric": "wasserstein_1d"},
    }
    if histogram is not None:
        processor["summary"] = {"histogram": histogram}
    return {
        "compute": {"progress_bar": False, "seed": 42},
        "dataloaders": {"loaders": loaders},
        "gap": {"outputs": {"path": str(out)}, "processors": [processor]},
    }


def _split_loader(data: Path) -> dict[str, Any]:
    return {
        "name": "d",
        "type": "parquet",
        "path": str(data),
        "batch_size": 50,
        "id_column": "id",
        "split": {"by": "part", "values": ["p", "q"]},
    }


def test_narrow_embedding_scored_on_all_its_dimensions(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """An 8-wide embedding with the default ``dims``: a score, 8 dimensions used, no warning."""
    out = tmp_path / "delta.parquet"

    with caplog.at_level(logging.WARNING):
        run(_job([_split_loader(_write(tmp_path / "d.parquet", 8, 1.0))], out))

    row = pq.read_table(out).to_pylist()[0]
    assert row["wasserstein_1d"] > 0
    assert row["wasserstein_1d_dims"] == 8
    assert not [r for r in caplog.records if "dims" in r.getMessage()]


def test_dims_above_the_width_warns_once(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """``dims: 128`` on an 8-wide embedding: one warning naming both, at the first batch."""
    out = tmp_path / "delta.parquet"

    with caplog.at_level(logging.WARNING):
        run(_job([_split_loader(_write(tmp_path / "d.parquet", 8, 1.0))], out, {"dims": 128}))

    warnings = [r.getMessage() for r in caplog.records if "dims" in r.getMessage()]
    assert len(warnings) == 1
    assert re.search(r"\b128\b", warnings[0])
    assert re.search(r"\b8\b", warnings[0])
    assert pq.read_table(out).to_pylist()[0]["wasserstein_1d_dims"] == 8


def test_dims_below_the_width(tmp_path: Path) -> None:
    """``dims: 4`` on an 8-wide embedding uses the first 4 dimensions."""
    out = tmp_path / "delta.parquet"

    run(_job([_split_loader(_write(tmp_path / "d.parquet", 8, 1.0))], out, {"dims": 4}))

    assert pq.read_table(out).to_pylist()[0]["wasserstein_1d_dims"] == 4


def test_source_and_target_of_different_widths(tmp_path: Path) -> None:
    """Source 8 wide, target 16 wide: error giving both widths."""
    loaders = [
        {"name": "a", "type": "parquet", "path": str(_write(tmp_path / "a.parquet", 8, 0.0)), "id_column": "id"},
        {"name": "b", "type": "parquet", "path": str(_write(tmp_path / "b.parquet", 16, 0.0, 1)), "id_column": "id"},
    ]

    job = _job(loaders, tmp_path / "delta.parquet")
    with pytest.raises(ValueError, match=r"\[gap\] .*8.*16"):
        run(job)
