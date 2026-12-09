"""Which device each processor uses: ``model.device`` > interface ``compute.device`` > root.

``auto`` below the root inherits the level above; ``auto`` at the root picks
``cuda`` when a GPU is available, else ``cpu``. An explicit ``cuda`` without
a GPU stops the job at startup, naming the level that asked for it.
"""

import re
from typing import Any

from dqm_ml_core.models.config import JobConfig
from dqm_ml_job.cli import _build_job, _init_dataloaders, _init_interfaces, _resolve_compute_config, run
import pytest
import torch

MODEL = "features.processors[embed].model.device"


def _config(root: str | None = None, features: str | None = None, model: str | None = None) -> dict[str, Any]:
    embed: dict[str, Any] = {"name": "embed", "type": "features_embeddings", "columns": {"input": ["image_bytes"]}}
    if model:
        embed["model"] = {"device": model}
    config: dict[str, Any] = {
        "compute": {"progress_bar": False},
        "dataloaders": {"loaders": [{"name": "d", "type": "parquet", "path": "does_not_exist.parquet"}]},
        "features": {"processors": [embed]},
    }
    if root:
        config["compute"]["device"] = root
    if features:
        config["features"]["compute"] = {"device": features}
    return config


def _device(config: dict[str, Any]) -> str:
    """The device of the embedding model, as the job resolves it."""
    validated = JobConfig.model_validate(config)
    processors, outputs = _init_interfaces(validated)
    _build_job(validated, _init_dataloaders(validated, _resolve_compute_config(validated)), processors, outputs)
    device: str = processors["features"]["embed"].target_device()
    return device


@pytest.mark.parametrize(
    ("levels", "expected"),
    [
        ({"root": "cpu"}, "cpu"),
        ({}, "cuda"),
        ({"model": "cuda"}, "cuda"),
        ({"root": "cpu", "features": "cuda"}, "cuda"),
        ({"root": "cuda", "model": "cpu"}, "cpu"),
        ({"root": "cpu", "features": "auto", "model": "auto"}, "cpu"),
    ],
    ids=["root_cpu", "nothing_set", "model_cuda", "features_cuda", "model_cpu", "auto_inherits"],
)
def test_precedence(monkeypatch: pytest.MonkeyPatch, levels: dict[str, str], expected: str) -> None:
    """With a GPU (faked), the most specific explicit level wins."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    assert _device(_config(**levels)) == expected


@pytest.mark.skipif(torch.cuda.is_available(), reason="needs a machine without GPU")
def test_auto_without_gpu() -> None:
    """Nothing set on a CPU-only machine: the model runs on ``cpu``."""
    assert _device(_config()) == "cpu"


@pytest.mark.parametrize(
    ("levels", "named"),
    [
        ({"root": "cuda"}, "compute.device"),
        ({"features": "cuda"}, "features.compute.device"),
        ({"model": "cuda"}, MODEL),
    ],
    ids=["root", "features", "model"],
)
def test_explicit_cuda_without_gpu(monkeypatch: pytest.MonkeyPatch, levels: dict[str, str], named: str) -> None:
    """``cuda`` asked without a GPU stops the job before any data is read, naming the level."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    job_config = _config(**levels)
    with pytest.raises(ValueError, match=rf"^{re.escape(named)}: cuda.*no GPU"):
        run(job_config)
