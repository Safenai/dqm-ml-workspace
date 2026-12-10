"""An interface ``compute`` block overrides the root one key by key; ``seed`` reaches every seeded step.

``features.compute`` / ``metrics.compute`` / ``gap.compute`` replace only the
keys they set, for the processors of that interface. ``seed`` seeds the
classifier of the ``pad`` gap metric. ``max_memory`` is
the size at which the features output is flushed to a new file
(``features.compute.max_memory`` first, then the root).
"""

from pathlib import Path
from typing import Any

from dqm_ml_job.cli import run
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import sklearn.svm
from tests.utils.images import jpeg_bytes, write_images_parquet
from tests.utils.seeds import get_test_seed
from tests.utils.vector_columns import vector_array


def _gap_job(data: Path, out: Path, seed: int | None) -> dict[str, Any]:
    config: dict[str, Any] = {
        "compute": {"progress_bar": False},
        "dataloaders": {
            "loaders": [
                {
                    "name": "d",
                    "type": "parquet",
                    "path": str(data),
                    "split": {"by": "part", "values": ["a", "b"]},
                    "id_column": "id",
                }
            ]
        },
        "gap": {
            "outputs": {"path": str(out)},
            "processors": [
                {"name": "pad", "type": "domain_gap", "columns": {"input": ["emb"]}, "distance": {"metric": "pad"}}
            ],
        },
    }
    if seed is not None:
        config["compute"]["seed"] = seed
    return config


@pytest.mark.parametrize(
    ("seed", "interfaces", "expected"),
    [(None, {}, 42), (7, {}, 7), (8, {}, 8), (7, {"gap": 9}, 9), (1, {"features": 2}, 1), (1, {"metrics": 2}, 1)],
    ids=["default", "root_7", "root_8", "gap_override", "features_override_not_seen", "metrics_override_not_seen"],
)
def test_pad_classifier_gets_the_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seed: int | None, interfaces: dict[str, int], expected: int
) -> None:
    """The ``pad`` classifier is built with ``gap.compute.seed``, else ``compute.seed`` (42 when unset).

    Another interface's ``compute.seed`` does not reach it.
    """
    rng = np.random.default_rng(get_test_seed())
    data = tmp_path / "data.parquet"
    pq.write_table(
        pa.table(
            {
                "emb": vector_array([rng.normal(0, 1, 60), rng.normal(0, 1, 60)]),
                "part": ["a", "b"] * 30,
                "id": list(range(60)),
            }
        ),
        data,
    )
    seen: list[Any] = []
    real_svc = sklearn.svm.SVC

    def recording_svc(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs.get("random_state"))
        return real_svc(*args, **kwargs)

    monkeypatch.setattr(sklearn.svm, "SVC", recording_svc)

    config = _gap_job(data, tmp_path / "gap.parquet", seed)
    for interface, interface_seed in interfaces.items():
        config.setdefault(interface, {})["compute"] = {"seed": interface_seed}
    run(config)

    assert seen == [expected]


def test_max_memory_flushes_the_features_output(tmp_path: Path) -> None:
    """A ``max_memory`` smaller than one batch of features writes one file per batch."""
    data = _image_data(tmp_path)
    config = _flush_job(data, tmp_path / "features_{}-{}.parquet")

    run(config)

    files = sorted(tmp_path.glob("features_*.parquet"))
    assert len(files) == 3
    assert sum(pq.read_metadata(f).num_rows for f in files) == 300


def _image_data(tmp_path: Path) -> Path:
    """300 small images with an ``id`` column."""
    images = [jpeg_bytes(seed % 10, size=8) for seed in range(300)]
    return write_images_parquet(tmp_path / "data.parquet", images, id=list(range(300)))


def _flush_job(data: Path, path: Path) -> dict[str, Any]:
    """A features job flushing after each batch of 100 rows (``max_memory`` far below one batch)."""
    return {
        "compute": {"progress_bar": False, "max_memory": "1KB"},
        "dataloaders": {
            "loaders": [{"name": "d", "type": "parquet", "path": str(data), "batch_size": 100, "id_column": "id"}]
        },
        "features": {
            "outputs": {"path": str(path)},
            "processors": [
                {
                    "name": "light",
                    "type": "image_features",
                    "columns": {"input": ["image_bytes"]},
                    "features": ["luminosity"],
                }
            ],
        },
    }


def test_max_memory_with_one_placeholder_keeps_every_part(tmp_path: Path) -> None:
    """With ``features_{}.parquet``, the parts after the first get a suffix: no row is lost."""
    data = _image_data(tmp_path)
    config = _flush_job(data, tmp_path / "features_{}.parquet")

    run(config)

    names = sorted(f.name for f in tmp_path.glob("features_*.parquet"))
    assert names == ["features_d-1.parquet", "features_d-2.parquet", "features_d.parquet"]
    assert sum(pq.read_metadata(tmp_path / n).num_rows for n in names) == 300


@pytest.mark.parametrize(
    ("root", "features", "files"), [(None, "1KB", 3), ("1KB", "1GB", 1)], ids=["features_only", "features_wins"]
)
def test_features_max_memory_overrides_the_root(tmp_path: Path, root: str | None, features: str, files: int) -> None:
    """``features.compute.max_memory`` sets the flush size of the features output, over the root value."""
    data = _image_data(tmp_path)
    config = _flush_job(data, tmp_path / "features_{}-{}.parquet")
    config["compute"].pop("max_memory")
    if root is not None:
        config["compute"]["max_memory"] = root
    config["features"]["compute"] = {"max_memory": features}

    run(config)

    assert len(list(tmp_path.glob("features_*.parquet"))) == files
