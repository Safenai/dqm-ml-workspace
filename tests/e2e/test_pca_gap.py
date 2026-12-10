"""End-to-end test of the ``pca`` encoder: a YAML job projects three columns, then measures a gap.

The PCA parameters are computed by scikit-learn on the reference rows and
written inline in the YAML, after a standard scaler, as the docs describe.
"""

from pathlib import Path

from dqm_ml_job.cli import execute
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from tests.utils.seeds import get_test_seed
import yaml

COLUMNS = ["length", "width", "weight"]


def _rows(rng: np.random.Generator, n: int, shift: float) -> np.ndarray:
    base = rng.normal(size=n)
    return np.column_stack(
        [10.0 * base + rng.normal(size=n) + shift, 3.0 * base + rng.normal(size=n), 0.1 * rng.normal(size=n)]
    )


def test_pca_then_gap(tmp_path: Path) -> None:
    """Three scalar columns, ``pca`` with ``scale``, then ``domain_gap``: the projection is the processor's column."""
    rng = np.random.default_rng(get_test_seed())
    reference, shifted = _rows(rng, 400, 0.0), _rows(rng, 400, 8.0)
    data = tmp_path / "data.parquet"
    rows = np.vstack([reference, shifted])
    parts = ["reference"] * 400 + ["shifted"] * 400
    pq.write_table(pa.table({**{c: rows[:, i] for i, c in enumerate(COLUMNS)}, "part": parts}), data)

    scaler = StandardScaler().fit(reference)
    pca = PCA(n_components=2).fit(scaler.transform(reference))
    config = {
        "compute": {"progress_bar": False, "seed": 42},
        "dataloaders": {
            "loaders": [
                {
                    "name": "data",
                    "type": "parquet",
                    "path": str(data),
                    "batch_size": 128,
                    "split": {"by": "part", "values": ["reference", "shifted"]},
                }
            ]
        },
        "features": {
            "outputs": {"path": str(tmp_path / "features_{}-{}.parquet"), "include": ["part"]},
            "processors": [
                {
                    "name": "shape_pca",
                    "type": "pca",
                    "columns": {"input": COLUMNS},
                    "encoder": {
                        "mean": (scaler.mean_ + scaler.scale_ * pca.mean_).tolist(),
                        "scale": scaler.scale_.tolist(),
                        "components": pca.components_.tolist(),
                    },
                }
            ],
        },
        "gap": {
            "outputs": {"path": str(tmp_path / "delta.parquet")},
            "processors": [
                {
                    "name": "gap",
                    "type": "domain_gap",
                    "columns": {"input": ["shape_pca"]},
                    "distance": {"metric": "mmd_linear"},
                }
            ],
        },
    }
    config_path = tmp_path / "pca.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))

    execute(["-p", str(config_path)])

    features = pa.concat_tables([pq.read_table(p) for p in sorted(tmp_path.glob("features_data_reference-*.parquet"))])
    assert features.schema.field("shape_pca").type == pa.list_(pa.float32(), 2)
    expected = pca.transform(scaler.transform(reference))
    projected = np.asarray(features.column("shape_pca").to_pylist(), dtype=np.float64)
    np.testing.assert_allclose(projected, expected, rtol=1e-4, atol=1e-4)
    gap = pq.read_table(tmp_path / "delta.parquet").to_pylist()
    assert len(gap) == 1
    # The shift moves the scaled mean by ~0.4 along the first component; sampling noise is ~0.01.
    assert gap[0]["mmd_linear"] > 0.1
