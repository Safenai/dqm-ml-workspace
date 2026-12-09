"""Small openTSNE maps built at runtime for the ``tsne`` encoder tests.

A map is an ``openTSNE.TSNEEmbedding`` fitted on a few clustered rows and
saved with ``pickle`` or ``joblib``, as a user would. The data, the map and
the file are all generated in the test's folder.
"""

from pathlib import Path
import pickle
from typing import Any, Literal

import joblib
import numpy as np
import openTSNE
import pyarrow as pa
import pyarrow.parquet as pq

from tests.utils.vector_columns import vector_array

WIDTH = 3
COLUMNS = [f"x{i}" for i in range(WIDTH)]
CENTRES = (0.0, 8.0)
COMPUTE = {"log_level": "warning", "progress_bar": False, "threads": 1, "seed": 42}


def clustered_rows(n_per_cluster: int = 40, seed: int = 0, width: int = WIDTH) -> np.ndarray:
    """Return two well-separated Gaussian clusters, float64, ``2 * n_per_cluster`` rows."""
    rng = np.random.default_rng(seed)
    return np.vstack([rng.normal(centre, 1.0, size=(n_per_cluster, width)) for centre in CENTRES])


def build_map(rows: np.ndarray, neighbors: Literal["annoy", "exact"] = "exact", seed: int = 0) -> Any:
    """Fit a small 2-D openTSNE map of ``rows`` (fast settings, fixed seed)."""
    affinities = openTSNE.affinity.PerplexityBasedNN(rows, perplexity=10, method=neighbors, random_state=seed, n_jobs=1)
    init = openTSNE.initialization.pca(rows, random_state=seed)
    embedding = openTSNE.TSNEEmbedding(init, affinities, random_state=seed, n_jobs=1)
    embedding = embedding.optimize(n_iter=50, exaggeration=12)
    return embedding.optimize(n_iter=50)


def save_map(embedding: Any, path: Path, how: Literal["pickle", "joblib"] = "pickle") -> Path:
    """Save ``embedding`` to ``path`` with ``pickle.dump`` or ``joblib.dump``."""
    if how == "joblib":
        joblib.dump(embedding, path)
    else:
        with path.open("wb") as handle:
            pickle.dump(embedding, handle)
    return path


def write_rows(path: Path, rows: np.ndarray, extra: dict[str, Any] | None = None) -> Path:
    """Write ``rows`` as scalar columns ``x0..`` and as one vector column ``emb``."""
    table = pa.table(
        {
            **{f"x{i}": rows[:, i] for i in range(rows.shape[1])},
            "emb": vector_array([rows[:, i] for i in range(rows.shape[1])]),
            "row": np.arange(len(rows)),
            **(extra or {}),
        }
    )
    pq.write_table(table, path)
    return path


def tsne_config(
    data: Path, out_dir: Path, encoder: dict[str, Any], name: str = "xy", batch_size: int = 32
) -> dict[str, Any]:
    """Build a job config running one ``tsne`` encoder over ``data``."""
    return {
        "compute": COMPUTE,
        "dataloaders": {"loaders": [{"name": "data", "type": "parquet", "path": str(data), "batch_size": batch_size}]},
        "features": {
            "outputs": {"path": str(out_dir / "features_{}-{}.parquet"), "include": ["row"]},
            "processors": [{"name": name, "type": "tsne", **encoder}],
        },
    }


def read_coordinates(out_dir: Path, column: str = "xy") -> np.ndarray:
    """Read the map column of the features files of ``out_dir``, ordered by ``row``."""
    table = pa.concat_tables([pq.read_table(p) for p in sorted(out_dir.glob("features_*.parquet"))])
    order = np.argsort(np.asarray(table.column("row")))
    return np.asarray(table.column(column).to_pylist(), dtype=np.float64)[order]
