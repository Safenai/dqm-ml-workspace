"""What the ``text_embedding`` settings do in a job, and the errors it raises.

- Behaviour: the model runs on ``compute.device``.
- Errors: an unknown model or a path, the removed keys, a null text, two
  input columns.
"""

from pathlib import Path
from typing import Any

from dqm_ml_job.cli import run
from dqm_ml_pytorch import text_embedding
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

MODEL = "antoinelouis/french-me5-small"


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A corpus with a ``text`` column and a second text ``other``."""
    path = tmp_path_factory.mktemp("text_embedding") / "texts.parquet"
    pq.write_table(pa.table({"text": ["le chat", "le chien"], "other": ["a", "b"]}), path)
    return path


def _config(data: Path, out: Path, processor: dict[str, Any], device: str = "cpu") -> dict[str, Any]:
    return {
        "compute": {"progress_bar": False, "seed": 42, "device": device},
        "dataloaders": {"loaders": [{"name": "d", "type": "parquet", "path": str(data)}]},
        "features": {
            "outputs": {"path": str(out / "features_{}.parquet")},
            "processors": [{"name": "emb", "type": "text_embedding", **processor}],
        },
    }


def test_runs_on_compute_device(data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The model is loaded on ``compute.device``."""
    devices: list[str] = []
    real = text_embedding.resolve_device

    def recording(device: str) -> str:
        devices.append(device)
        return real(device)

    monkeypatch.setattr(text_embedding, "resolve_device", recording)
    run(_config(data, tmp_path, {"columns": {"input": ["text"]}, "model": MODEL}))
    assert devices == ["cpu"]
    table = pq.read_table(next(tmp_path.glob("features_*.parquet")))
    assert table.schema.field("emb").type == pa.list_(pa.float32(), 384)


@pytest.mark.parametrize(
    ("settings", "match"),
    [
        ({"model": "intfloat/multilingual-e5-small"}, r"model 'intfloat/multilingual-e5-small' is not supported; "),
        ({"model": "models/me5"}, r"use one of: antoinelouis/french-me5-small"),
        ({"model": MODEL, "revision": "main"}, r"'revision' was removed"),
        ({"model": MODEL, "prompt": "query: "}, r"'prompt' was removed"),
        ({"model": MODEL, "dims": 128}, r"'dims' was removed"),
        ({"model": MODEL, "columns": {"input": ["text", "other"]}}, r"exactly one text input column"),
        ({"model": MODEL, "columns": {"input": ["text"], "exclude": ["other"]}}, r"columns.exclude does not apply"),
    ],
    ids=["unknown_model", "path", "revision", "prompt", "dims", "two_columns", "exclude"],
)
def test_config_errors(data: Path, tmp_path: Path, settings: dict[str, Any], match: str) -> None:
    """Each bad setting stops the job at startup."""
    job_config = _config(data, tmp_path, {"columns": {"input": ["text"]}, **settings})
    with pytest.raises(ValueError, match=match):
        run(job_config)


def test_null_text_names_the_row(tmp_path: Path) -> None:
    """A null text stops the job, naming the row."""
    data = tmp_path / "nulls.parquet"
    pq.write_table(pa.table({"text": ["chat", None]}), data)
    job_config = _config(data, tmp_path, {"columns": {"input": ["text"]}, "model": MODEL})
    with pytest.raises(ValueError, match=r"\[emb\].*null.*row 1"):
        run(job_config)
