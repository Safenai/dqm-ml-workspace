"""Maps pickled by other openTSNE versions load in the ``tsne`` encoder.

Run by the ``tsne_compat`` nox session, which first builds the maps (one per
openTSNE version and neighbor method) into ``DQM_ML_TSNE_COMPAT_DIR``. Each
map is loaded through a job running the encoder, which places a few rows.
Skipped when the variable is not set.
"""

import os
from pathlib import Path

from dqm_ml_job.cli import run
import numpy as np
import pytest
from tests.utils.tsne_maps import read_coordinates, tsne_config, write_rows

COMPAT_DIR = os.environ.get("DQM_ML_TSNE_COMPAT_DIR")

pytestmark = pytest.mark.skipif(
    not COMPAT_DIR, reason="DQM_ML_TSNE_COMPAT_DIR is not set (see the tsne_compat session)"
)

MAPS = sorted(Path(COMPAT_DIR).glob("opentsne-*.pkl")) if COMPAT_DIR else []


@pytest.mark.parametrize("map_file", MAPS, ids=[p.stem for p in MAPS])
def test_map_loads_and_places_rows(map_file: Path, tmp_path: Path) -> None:
    """The encoder loads the map and places every row with finite coordinates."""
    rng = np.random.default_rng(1)
    rows = np.vstack([rng.normal(centre, 1.0, size=(5, 4)) for centre in (0.0, 8.0)])
    data = write_rows(tmp_path / "rows.parquet", rows)
    encoder = {"columns": {"input": ["x0", "x1", "x2", "x3"]}, "encoder": {"path": str(map_file)}}

    run(tsne_config(data, tmp_path / "out", encoder))

    placed = read_coordinates(tmp_path / "out")
    assert placed.shape == (10, 2)
    assert np.isfinite(placed).all()
