"""End-to-end test of the ``angle`` transform: a YAML job writes the sine and the cosine, then measures gaps.

Headings just west of north (350° to 360°) and just east of it (0° to
10°) are far apart as raw values but close on the circle; headings around
south are far from both. The Domain Gap reads the two columns together,
stacked into one vector by a ``pca`` with identity components.
"""

from pathlib import Path

from dqm_ml_job.cli import execute
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tests.utils.seeds import get_test_seed
import yaml

PARTS = {"west_of_north": (350.0, 360.0), "east_of_north": (0.0, 10.0), "south": (170.0, 190.0)}


def test_angle_then_gap(tmp_path: Path) -> None:
    """``angle`` in degrees, ``<column>_sin`` and ``<column>_cos`` stacked, then ``domain_gap``."""
    rng = np.random.default_rng(get_test_seed())
    n = 300
    headings = np.concatenate([rng.uniform(low, high, n) for low, high in PARTS.values()])
    parts = [part for part in PARTS for _ in range(n)]
    data = tmp_path / "data.parquet"
    pq.write_table(pa.table({"id": np.arange(len(parts)), "heading": headings, "part": parts}), data)

    config = {
        "compute": {"progress_bar": False, "seed": 42},
        "dataloaders": {
            "loaders": [
                {
                    "name": "data",
                    "type": "parquet",
                    "path": str(data),
                    "id_column": "id",
                    "batch_size": 128,
                    "split": {"by": "part", "values": list(PARTS)},
                }
            ]
        },
        "features": {
            "outputs": {"path": str(tmp_path / "features_{}-{}.parquet"), "include": ["heading"]},
            "processors": [
                {"name": "heading_angle", "type": "angle", "columns": {"input": ["heading"]}, "unit": "degrees"},
                {
                    "name": "heading_vector",
                    "type": "pca",
                    "columns": {"input": ["heading_sin", "heading_cos"]},
                    "encoder": {"mean": [0.0, 0.0], "components": [[1.0, 0.0], [0.0, 1.0]]},
                },
            ],
        },
        "gap": {
            "outputs": {"path": str(tmp_path / "gap.parquet")},
            "processors": [
                {
                    "name": "heading_gap",
                    "type": "domain_gap",
                    "columns": {"input": ["heading_vector"]},
                    "distance": {"metric": "mmd_linear"},
                }
            ],
        },
    }
    config_path = tmp_path / "angle.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))

    execute(["-p", str(config_path)])

    features = pa.concat_tables([pq.read_table(p) for p in sorted(tmp_path.glob("features_data_south-*.parquet"))])
    np.testing.assert_allclose(
        features.column("heading_cos").to_numpy(), np.cos(np.radians(features.column("heading").to_numpy()))
    )
    gap = pq.read_table(tmp_path / "gap.parquet").to_pandas()
    scores = {
        frozenset((source.removeprefix("data_"), target.removeprefix("data_"))): score
        for source, target, score in zip(
            gap["selection_source"], gap["selection_target"], gap["mmd_linear"], strict=True
        )
    }
    near_north = scores[frozenset(("west_of_north", "east_of_north"))]
    assert near_north < scores[frozenset(("west_of_north", "south"))] / 5
    assert near_north < scores[frozenset(("east_of_north", "south"))] / 5
