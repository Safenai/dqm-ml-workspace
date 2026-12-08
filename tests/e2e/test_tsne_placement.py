"""End-to-end test of the ``tsne`` encoder: a YAML job places three columns on a pickled map.

The map is built with openTSNE and pickled in the test's folder, as a user
would; the job reads it from ``encoder.path``.
"""

from pathlib import Path

from dqm_ml_job.cli import execute
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tests.utils.tsne_maps import COLUMNS, build_map, clustered_rows, save_map, write_rows
import yaml


def test_three_columns_on_a_pickled_map(tmp_path: Path) -> None:
    """The features file holds a ``FixedSizeList<float32>[2]`` column named after the processor."""
    map_file = save_map(build_map(clustered_rows()), tmp_path / "map.pkl", how="joblib")
    data = write_rows(tmp_path / "data.parquet", clustered_rows(n_per_cluster=10, seed=5))
    config = {
        "compute": {"progress_bar": False, "seed": 42},
        "dataloaders": {"loaders": [{"name": "data", "type": "parquet", "path": str(data), "batch_size": 8}]},
        "features": {
            "outputs": {"path": str(tmp_path / "features_{}-{}.parquet"), "include": ["row"]},
            "processors": [
                {
                    "name": "quality_map",
                    "type": "tsne",
                    "columns": {"input": COLUMNS},
                    "encoder": {"path": str(map_file)},
                }
            ],
        },
    }
    config_path = tmp_path / "tsne.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))

    execute(["-p", str(config_path)])

    tables = [pq.read_table(p) for p in sorted(tmp_path.glob("features_*.parquet"))]
    table = pa.concat_tables(tables)
    assert table.schema.field("quality_map").type == pa.list_(pa.float32(), 2)
    assert table.num_rows == 20
    assert np.isfinite(np.asarray(table.column("quality_map").to_pylist())).all()
