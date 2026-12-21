"""What the ``errors`` blocks do in a job.

An interface ``errors`` block overrides only the keys it writes, for that
interface only. ``errors.default`` is the action of every policy left
unset. ``max_failure_rate`` is the share of failed images among the images
processed.
"""

import math
from pathlib import Path
from typing import Any

from dqm_ml_core.models.config import JobConfig
from dqm_ml_images.visual_features import VisualFeaturesProcessor
from dqm_ml_job.cli import _build_errors_by_interface, run
from dqm_ml_job.dataloaders.parquet import ParquetDataLoader
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tests.utils.images import jpeg_bytes, truncated_jpeg, write_images_parquet

IMAGE_PROCESSORS = {
    "image_features": {"name": "visual", "type": "image_features", "features": ["luminosity"]},
    "features_embeddings": {
        "name": "embedding",
        "type": "features_embeddings",
        "model": {"arch": "resnet18", "n_layer_feature": -2, "device": "cpu"},
        "infer": {"batch_size": 4, "width": 32, "height": 32},
    },
}


def _job(data: Path, out: Path, processor: str, errors: dict[str, Any] | None = None) -> dict[str, Any]:
    config: dict[str, Any] = {
        "compute": {"progress_bar": False},
        "dataloaders": {"loaders": [{"name": "images", "type": "parquet", "path": str(data), "batch_size": 10}]},
        "features": {
            "outputs": {"path": str(out)},
            "processors": [{**IMAGE_PROCESSORS[processor], "columns": {"input": ["image_bytes"]}}],
        },
    }
    if errors is not None:
        config["errors"] = errors
    return config


def test_interface_block_overrides_only_its_keys() -> None:
    """Interface blocks keep the root ``max_failure_rate``; the root block is not changed."""
    config = {
        "dataloaders": {"loaders": [{"name": "d", "type": "parquet", "path": "d.parquet"}]},
        "errors": {"max_failure_rate": 0.5, "default": "fail_fast"},
        "features": {"errors": {"images": {"on_decode_failure": "silent_fail"}}},
        "metrics": {"errors": {"tabular": {"on_missing_column": "silent_fail"}}},
    }
    validated = JobConfig.model_validate(config)
    root_before = validated.errors.model_dump() if validated.errors else None

    errors = _build_errors_by_interface(validated)

    assert errors["features"].max_failure_rate == 0.5
    assert errors["features"].policy("images", "on_decode_failure") == "silent_fail"
    assert errors["features"].policy("images", "on_transform_error") == "fail_fast"
    assert errors["metrics"].max_failure_rate == 0.5
    assert errors["metrics"].policy("tabular", "on_missing_column") == "silent_fail"
    assert errors["gap"].max_failure_rate == 0.5
    assert errors["metrics"].images is None
    assert validated.errors is not None
    assert validated.errors.model_dump() == root_before


@pytest.mark.parametrize("processor", sorted(IMAGE_PROCESSORS))
def test_default_is_the_fallback_of_unset_policies(tmp_path: Path, processor: str) -> None:
    """``default: fail_fast`` alone aborts on an undecodable image; a policy set to ``silent_fail`` wins."""
    data = write_images_parquet(tmp_path / "data.parquet", [jpeg_bytes(i) for i in range(9)] + [truncated_jpeg()])
    out = tmp_path / "features.parquet"

    job = _job(data, out, processor, {"default": "fail_fast", "max_failure_rate": 1.0})
    with pytest.raises(OSError, match=r"(?i)truncated|image file"):
        run(job)

    errors = {"default": "fail_fast", "max_failure_rate": 1.0, "images": {"on_decode_failure": "silent_fail"}}
    run(_job(data, out, processor, errors))
    assert pq.read_table(out).num_rows == 10


@pytest.mark.parametrize("processor", sorted(IMAGE_PROCESSORS))
def test_failure_rate_counts_every_image(tmp_path: Path, processor: str) -> None:
    """One corrupt image in ten: 10% passes ``max_failure_rate: 0.2`` and aborts ``0.05``, naming the rate."""
    images = [jpeg_bytes(i) for i in range(9)] + [truncated_jpeg()]
    data = write_images_parquet(tmp_path / "data.parquet", images)
    out = tmp_path / "features.parquet"

    run(_job(data, out, processor, {"max_failure_rate": 0.2}))
    assert pq.read_table(out).num_rows == 10

    job = _job(data, out, processor, {"max_failure_rate": 0.05})
    with pytest.raises(RuntimeError, match=r"10\.0% \(1 of 10 samples\) exceeds max 5\.0%"):
        run(job)


def _missing_column_job(
    tmp_path: Path, errors: dict[str, Any], interface_errors: dict[str, Any] | None
) -> dict[str, Any]:
    data = tmp_path / "data.parquet"
    pq.write_table(pa.table({"id": [1, 2, 3], "a": [1.0, None, 3.0]}), data)
    metrics: dict[str, Any] = {
        "outputs": {"path": str(tmp_path / "metrics.parquet")},
        "processors": [{"name": "c", "type": "completeness", "columns": {"input": ["a", "absent"]}}],
    }
    if interface_errors is not None:
        metrics["errors"] = interface_errors
    return {
        "compute": {"progress_bar": False},
        "errors": errors,
        "dataloaders": {"loaders": [{"name": "d", "type": "parquet", "path": str(data), "id_column": "id"}]},
        "metrics": metrics,
    }


@pytest.mark.parametrize(
    ("errors", "interface_errors", "fails"),
    [
        ({}, None, True),
        ({"tabular": {"on_missing_column": "silent_fail"}}, None, False),
        ({"default": "silent_fail"}, None, False),
        ({"default": "fail_fast"}, None, True),
        ({"default": "fail_fast"}, {"tabular": {"on_missing_column": "silent_fail"}}, False),
        ({}, {"tabular": {"on_missing_column": "fail_fast"}}, True),
        ({}, {"default": "fail_fast"}, True),
    ],
    ids=[
        "fail_fast_by_default",
        "root_policy",
        "root_default_silent",
        "root_default",
        "interface_policy_wins",
        "interface_policy",
        "interface_default",
    ],
)
def test_missing_column_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    errors: dict[str, Any],
    interface_errors: dict[str, Any] | None,
    fails: bool,
) -> None:
    """A metrics input column absent from the data: an error, or computed without it with ``silent_fail``.

    Here a loader that does not report the columns of its data, like a
    third-party loader: the job finds the missing column on the first batch.

    ``on_missing_column`` is ``fail_fast`` by default.

    ``on_missing_column`` wins over ``default``; an interface block wins over the root one.
    """
    get_selections = ParquetDataLoader.get_selections

    def unreported_columns(loader: ParquetDataLoader) -> list[Any]:
        selections = get_selections(loader)
        loader.data_columns = None
        return selections

    monkeypatch.setattr(ParquetDataLoader, "get_selections", unreported_columns)
    config = _missing_column_job(tmp_path, errors, interface_errors)

    if fails:
        with pytest.raises(ValueError, match=r"\[c\] input column 'absent' is not in the data of selection 'd'"):
            run(config)
    else:
        run(config)
        assert pq.read_table(tmp_path / "metrics.parquet").num_rows == 1


def _features_job(
    data: Path, out: Path, processor: str, root: dict[str, Any], features: dict[str, Any]
) -> dict[str, Any]:
    config = _job(data, out, processor, root)
    config["features"]["errors"] = features
    return config


@pytest.mark.parametrize("processor", sorted(IMAGE_PROCESSORS))
def test_unsupported_format_policy(tmp_path: Path, processor: str) -> None:
    """Bytes that are no image: the job stops, unless ``on_unsupported_format`` is ``silent_fail``.

    ``on_unsupported_format`` is ``fail_fast`` by default;
    ``features.errors.images.on_unsupported_format: silent_fail`` skips the image.
    """
    data = write_images_parquet(tmp_path / "data.parquet", [jpeg_bytes(i) for i in range(9)] + [b"not an image"])
    out = tmp_path / "features.parquet"

    job = _job(data, out, processor, {"max_failure_rate": 1.0})
    with pytest.raises(OSError, match="cannot identify image"):
        run(job)

    run(
        _features_job(
            data, out, processor, {"max_failure_rate": 1.0}, {"images": {"on_unsupported_format": "silent_fail"}}
        )
    )
    assert pq.read_table(out).num_rows == 10


def test_transform_error_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failure after decoding follows ``on_transform_error``.

    Root ``fail_fast`` stops the job; ``features.errors.images.on_transform_error: silent_fail``
    skips the image.
    """
    data = write_images_parquet(tmp_path / "data.parquet", [jpeg_bytes(i) for i in range(4)])
    out = tmp_path / "features.parquet"

    def broken(self: Any, decoded: Any) -> Any:
        raise RuntimeError("transform failed")

    monkeypatch.setattr(VisualFeaturesProcessor, "_to_gray", broken)
    root = {"max_failure_rate": 1.0, "images": {"on_transform_error": "fail_fast"}}

    job = _job(data, out, "image_features", root)
    with pytest.raises(RuntimeError, match="transform failed"):
        run(job)

    run(_features_job(data, out, "image_features", root, {"images": {"on_transform_error": "silent_fail"}}))
    luminosity = pq.read_table(out).column("image_bytes_luminosity").to_pylist()
    assert len(luminosity) == 4
    assert all(math.isnan(v) for v in luminosity)


def test_features_default_and_failure_rate(tmp_path: Path) -> None:
    """``features.errors.default`` and ``max_failure_rate`` apply to the features processors.

    ``features.errors.default: fail_fast`` stops on an undecodable image;
    ``features.errors.max_failure_rate`` replaces the root rate (10% fails at 0.05).
    """
    data = write_images_parquet(tmp_path / "data.parquet", [jpeg_bytes(i) for i in range(9)] + [truncated_jpeg()])
    out = tmp_path / "features.parquet"

    run(_job(data, out, "image_features", {"max_failure_rate": 1.0}))
    job = _features_job(data, out, "image_features", {"max_failure_rate": 1.0}, {"default": "fail_fast"})
    with pytest.raises(OSError, match=r"(?i)truncated|image file"):
        run(job)
    job = _features_job(data, out, "image_features", {"max_failure_rate": 1.0}, {"max_failure_rate": 0.05})
    with pytest.raises(RuntimeError, match=r"exceeds max 5\.0%"):
        run(job)
