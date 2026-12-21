"""The storage of a loader: its own, else ``dataloaders.storage``, else the root ``storage``.

The output writers keep theirs: the interface ``storage``, else the root one.
Each S3 bucket is served here by a local folder of the same name, so the
test shows which storage block each loader read its file with.
"""

from pathlib import Path
from typing import Any

from dqm_ml_job.cli import run
from dqm_ml_job.dataloaders import files as files_module
from dqm_ml_job.outputwriter import parquet as writer_module
import pyarrow.fs as pafs
import pyarrow.parquet as pq
import pytest
from tests.utils.images import jpeg_bytes, write_images_parquet


def _bucket(name: str) -> dict[str, Any]:
    return {"type": "s3", "bucket": name, "endpoint": "http://localhost:9", "access_key": "k", "secret_key": "s"}


@pytest.fixture
def buckets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Serve bucket ``b`` from ``tmp_path/s3/b``; each holds image ``data.parquet`` with its name in ``source``."""
    root = tmp_path / "s3"
    for name in ("shared", "own", "root"):
        (root / name).mkdir(parents=True)
        write_images_parquet(root / name / "data.parquet", [jpeg_bytes(0, size=8)] * 2, id=[1, 2], source=[name, name])
    monkeypatch.setattr(
        files_module,
        "get_s3_filesystem",
        lambda storage: pafs.SubTreeFileSystem(str(root / storage.bucket), pafs.LocalFileSystem()),
    )
    return root


def _features(path: str, storage: dict[str, Any] | None = None) -> dict[str, Any]:
    features: dict[str, Any] = {
        "outputs": {"path": path, "include": ["source"]},
        "processors": [
            {
                "name": "light",
                "type": "image_features",
                "columns": {"input": ["image_bytes"]},
                "features": ["luminosity"],
            }
        ],
    }
    if storage:
        features["storage"] = storage
    return features


def _sources(pattern: str, folder: Path) -> dict[str, set[str]]:
    return {f.name: set(pq.read_table(f).column("source").to_pylist()) for f in folder.glob(pattern)}


def test_loaders_inherit_dataloaders_storage(buckets: Path, tmp_path: Path) -> None:
    """``dataloaders.storage`` (bucket ``shared``) reads loader ``a``; loader ``b`` keeps its own (``own``)."""
    out = tmp_path / "features_{}-{}.parquet"
    config = {
        "compute": {"progress_bar": False},
        "dataloaders": {
            "storage": _bucket("shared"),
            "loaders": [
                {"name": "a", "type": "parquet", "path": "data.parquet", "id_column": "id"},
                {"name": "b", "type": "parquet", "path": "data.parquet", "id_column": "id", "storage": _bucket("own")},
            ],
        },
        "features": _features(str(out)),
    }

    run(config)

    sources = _sources("features_*.parquet", tmp_path)
    assert sources == {"features_a-0.parquet": {"shared"}, "features_b-0.parquet": {"own"}}


def test_loaders_inherit_the_root_storage(buckets: Path, tmp_path: Path) -> None:
    """Without ``dataloaders.storage``, the root storage (bucket ``root``) reads loader ``a``; ``b`` keeps its own."""
    out = tmp_path / "features_{}-{}.parquet"
    config = {
        "storage": _bucket("root"),
        "compute": {"progress_bar": False},
        "dataloaders": {
            "loaders": [
                {"name": "a", "type": "parquet", "path": "data.parquet", "id_column": "id"},
                {"name": "b", "type": "parquet", "path": "data.parquet", "id_column": "id", "storage": _bucket("own")},
            ],
        },
        "features": _features(str(out), storage={"type": "local"}),
    }

    run(config)

    sources = _sources("features_*.parquet", tmp_path)
    assert sources == {"features_a-0.parquet": {"root"}, "features_b-0.parquet": {"own"}}


def test_dataloaders_storage_wins_over_the_root_storage(buckets: Path, tmp_path: Path) -> None:
    """With both set, a loader without its own storage reads through ``dataloaders.storage`` (bucket ``shared``)."""
    out = tmp_path / "features_{}-{}.parquet"
    config = {
        "storage": _bucket("root"),
        "compute": {"progress_bar": False},
        "dataloaders": {
            "storage": _bucket("shared"),
            "loaders": [{"name": "a", "type": "parquet", "path": "data.parquet", "id_column": "id"}],
        },
        "features": _features(str(out), storage={"type": "local"}),
    }

    run(config)

    assert _sources("features_*.parquet", tmp_path) == {"features_a-0.parquet": {"shared"}}


def test_writers_use_the_interface_storage_then_the_root_storage(
    buckets: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ``features`` output goes to the root bucket; the ``metrics`` output, with a local storage, stays local."""
    monkeypatch.setattr(
        writer_module, "get_s3_filesystem", lambda storage: pafs.SubTreeFileSystem(str(buckets), pafs.LocalFileSystem())
    )
    local = tmp_path / "local"
    local.mkdir()
    config = {
        "storage": _bucket("root"),
        "compute": {"progress_bar": False},
        "dataloaders": {
            "storage": _bucket("shared"),
            "loaders": [{"name": "a", "type": "parquet", "path": "data.parquet", "id_column": "id"}],
        },
        "features": _features("features.parquet"),
        "metrics": {
            "storage": {"type": "local"},
            "outputs": {"path": str(local / "metrics.parquet")},
            "processors": [{"name": "comp", "type": "completeness", "columns": {"input": ["source"]}}],
        },
    }

    run(config)

    assert _sources("features.parquet", buckets / "root") == {"features.parquet": {"shared"}}
    assert (local / "metrics.parquet").exists()
