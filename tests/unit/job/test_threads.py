"""``compute.threads`` caps the CPU threads of the job.

When set, it sizes the pyarrow CPU and I/O pools and torch's intra-op pool
(and openTSNE's ``n_jobs``). An interface ``compute.threads`` applies while
that interface's processors run, on every batch; the loaders read under the
root value. Without ``threads`` anywhere the pools keep their defaults.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from dqm_ml_core.metrics.completeness import CompletenessProcessor
from dqm_ml_images.visual_features import VisualFeaturesProcessor
from dqm_ml_job.cli import run
from dqm_ml_pytorch.domain_gap import DomainGapProcessor
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tests.utils.images import jpeg_bytes
from tests.utils.seeds import get_test_seed
from tests.utils.tsne_maps import build_map, clustered_rows, read_coordinates, save_map, tsne_config, write_rows
from tests.utils.vector_columns import vector_array
import torch


def _counts() -> tuple[int, int, int]:
    return pa.cpu_count(), pa.io_thread_count(), torch.get_num_threads()


@pytest.fixture(autouse=True)
def restore_pools() -> Iterator[None]:
    """Restore the process-wide thread settings after each test."""
    before = _counts()
    yield
    pa.set_cpu_count(before[0])
    pa.set_io_thread_count(before[1])
    torch.set_num_threads(before[2])


@pytest.fixture
def data(tmp_path: Path) -> Path:
    """Two normal columns, their vector ``emb``, small images and an id, 300 rows."""
    rng = np.random.default_rng(get_test_seed())
    path = tmp_path / "data.parquet"
    x0, x1 = rng.normal(0, 1, 300), rng.normal(0, 1, 300)
    images = [jpeg_bytes(seed % 10, size=8) for seed in range(300)]
    table = pa.table({"x0": x0, "x1": x1, "emb": vector_array([x0, x1]), "image_bytes": images, "id": range(300)})
    pq.write_table(table, path)
    return path


def _job(data: Path, compute: dict[str, Any] | None = None, **interfaces: dict[str, Any]) -> dict[str, Any]:
    config: dict[str, Any] = {
        "compute": {"progress_bar": False, **(compute or {})},
        "dataloaders": {
            "loaders": [{"name": "d", "type": "parquet", "path": str(data), "batch_size": 100, "id_column": "id"}]
        },
        "features": {
            "processors": [
                {
                    "name": "light",
                    "type": "image_features",
                    "columns": {"input": ["image_bytes"]},
                    "features": ["luminosity"],
                }
            ]
        },
        "metrics": {"processors": [{"name": "completeness", "type": "completeness", "columns": {"input": ["x0"]}}]},
        "gap": {
            "processors": [
                {
                    "name": "gap",
                    "type": "domain_gap",
                    "columns": {"input": ["emb"]},
                    "distance": {"metric": "mmd_linear"},
                }
            ]
        },
    }
    for interface, block in interfaces.items():
        config[interface]["compute"] = block
    return config


def test_threads_sets_the_pools(data: Path) -> None:
    """After a job with ``threads: 2``, the pyarrow pools and torch use 2 threads."""
    run(_job(data, {"threads": 2}))

    assert _counts() == (2, 2, 2)


def test_no_threads_keeps_the_defaults(data: Path) -> None:
    """Without ``threads`` the pools are not touched."""
    before = _counts()

    run(_job(data))

    assert _counts() == before


def test_interface_threads_apply_on_every_batch(data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each interface's ``compute.threads`` (3, 1, 4) applies to its processors, on every batch."""
    seen: dict[str, list[tuple[int, int, int]]] = {"features": [], "metrics": [], "gap": []}
    compute_features = VisualFeaturesProcessor.compute_features
    compute_batch_metric = CompletenessProcessor.compute_batch_metric
    gap_batch_metric = DomainGapProcessor.compute_batch_metric

    def features(self: Any, *args: Any, **kwargs: Any) -> Any:
        seen["features"].append(_counts())
        return compute_features(self, *args, **kwargs)

    def metrics(self: Any, *args: Any, **kwargs: Any) -> Any:
        seen["metrics"].append(_counts())
        return compute_batch_metric(self, *args, **kwargs)

    def gap(self: Any, *args: Any, **kwargs: Any) -> Any:
        seen["gap"].append(_counts())
        return gap_batch_metric(self, *args, **kwargs)

    monkeypatch.setattr(VisualFeaturesProcessor, "compute_features", features)
    monkeypatch.setattr(CompletenessProcessor, "compute_batch_metric", metrics)
    monkeypatch.setattr(DomainGapProcessor, "compute_batch_metric", gap)

    run(_job(data, {"threads": 2}, features={"threads": 3}, metrics={"threads": 1}, gap={"threads": 4}))

    assert seen == {"features": [(3, 3, 3)] * 3, "metrics": [(1, 1, 1)] * 3, "gap": [(4, 4, 4)] * 3}


def test_results_do_not_depend_on_threads(tmp_path: Path) -> None:
    """The ``tsne`` encoder places the same rows at the same coordinates with ``threads: 1`` and ``threads: 4``."""
    map_path = save_map(build_map(clustered_rows()), tmp_path / "map.pkl")
    data = write_rows(tmp_path / "rows.parquet", clustered_rows(n_per_cluster=20, seed=1))
    placed = []
    for threads in (1, 4):
        out = tmp_path / f"out_{threads}"
        config = tsne_config(data, out, {"columns": {"input": ["emb"]}, "encoder": {"path": str(map_path)}})
        config["compute"] = {**config["compute"], "threads": threads}
        run(config)
        placed.append(read_coordinates(out))

    np.testing.assert_allclose(placed[0], placed[1], rtol=1e-6, atol=1e-9)
