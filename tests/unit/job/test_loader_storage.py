"""``dataloaders.storage`` is the storage of every loader without its own.

Each S3 bucket is served here by a local folder of the same name, so the
test shows which storage block each loader read its file with.
"""

from pathlib import Path
from typing import Any

from dqm_ml_job.cli import run
from dqm_ml_job.dataloaders import files as files_module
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
    for name in ("shared", "own"):
        (root / name).mkdir(parents=True)
        write_images_parquet(root / name / "data.parquet", [jpeg_bytes(0, size=8)] * 2, id=[1, 2], source=[name, name])
    monkeypatch.setattr(
        files_module,
        "get_s3_filesystem",
        lambda storage: pafs.SubTreeFileSystem(str(root / storage.bucket), pafs.LocalFileSystem()),
    )
    return root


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
        "features": {
            "outputs": {"path": str(out), "include": ["source"]},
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

    run(config)

    sources = {f.name: set(pq.read_table(f).column("source").to_pylist()) for f in tmp_path.glob("features_*.parquet")}
    assert sources == {"features_a-0.parquet": {"shared"}, "features_b-0.parquet": {"own"}}
