"""What the ``image_features`` settings do in a job.

- ``features`` lists the features computed (all four by default).
- ``batch_size`` caps the number of images decoded at once: a loader batch
  is worked through in groups of that size, with the same results. Larger
  than the loader batch, the whole loader batch is used and a warning says so.
- ``laplacian_kernel`` is ``3x3`` or ``5x5``.
- ``luminosity_weights`` (BT.709 by default) converts every RGB image to
  gray, whatever ``grayscale``.
- ``clip_percentiles`` clips each image to its own percentiles, then
  stretches that range to [0, 1].
"""

import logging
from pathlib import Path
from typing import Any

from dqm_ml_images.visual_features import VisualFeaturesProcessor
from dqm_ml_job.cli import run
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tests.utils.images import jpeg_bytes, write_images_parquet

ROWS = 120
FEATURES = ["luminosity", "contrast", "blur", "entropy"]


@pytest.fixture
def data(tmp_path: Path) -> Path:
    """120 random JPEG images with an id."""
    return write_images_parquet(
        tmp_path / "images.parquet", [jpeg_bytes(seed=i, size=24) for i in range(ROWS)], id=list(range(ROWS))
    )


def _job(data: Path, out: Path, **settings: Any) -> dict[str, Any]:
    processor = {"name": "visual", "type": "image_features", "columns": {"input": ["image_bytes"]}, **settings}
    return {
        "compute": {"progress_bar": False},
        "dataloaders": {
            "loaders": [{"name": "d", "type": "parquet", "path": str(data), "batch_size": 100, "id_column": "id"}]
        },
        "features": {"outputs": {"path": str(out)}, "processors": [processor]},
    }


def _features(out: Path) -> list[str]:
    return [c for c in pq.read_table(out).column_names if c.startswith("image_bytes_")]


def test_only_the_listed_features(data: Path, tmp_path: Path) -> None:
    """``features: [blur]`` writes only the blur column."""
    out = tmp_path / "features.parquet"

    run(_job(data, out, features=["blur"]))

    assert _features(out) == ["image_bytes_blur"]


def test_all_four_by_default(data: Path, tmp_path: Path) -> None:
    """Without ``features``, the four features are written."""
    out = tmp_path / "features.parquet"

    run(_job(data, out))

    assert _features(out) == [f"image_bytes_{f}" for f in FEATURES]


def _group_sizes(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record the number of images of each group the processor computes."""
    sizes: list[int] = []
    compute_group = VisualFeaturesProcessor._compute_group

    def spy(self: VisualFeaturesProcessor, values: list[Any], offset: int, column: str = "") -> dict[str, pa.Array]:
        sizes.append(len(values))
        return compute_group(self, values, offset, column)

    monkeypatch.setattr(VisualFeaturesProcessor, "_compute_group", spy)
    return sizes


def test_batch_size_splits_the_loader_batch(data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``batch_size: 16`` under a loader batch of 100: groups of at most 16, same values as one group per batch."""
    whole = tmp_path / "whole.parquet"
    run(_job(data, whole, batch_size=100))
    sizes = _group_sizes(monkeypatch)
    split = tmp_path / "split.parquet"

    run(_job(data, split, batch_size=16))

    assert max(sizes) == 16
    assert sum(sizes) == ROWS
    assert pq.read_table(split).equals(pq.read_table(whole))


def test_batch_size_above_the_loader_batch_warns(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """``batch_size: 500`` above a loader batch of 100: whole loader batches, one warning."""
    sizes = _group_sizes(monkeypatch)

    with caplog.at_level(logging.WARNING):
        run(_job(data, tmp_path / "features.parquet", batch_size=500))

    assert sizes == [100, 20]
    warnings = [r for r in caplog.records if "batch_size" in r.getMessage() and r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "500" in warnings[0].getMessage()


def test_laplacian_kernel_values(data: Path, tmp_path: Path) -> None:
    """``7x7`` is rejected, naming the two accepted values."""
    job = _job(data, tmp_path / "features.parquet", laplacian_kernel="7x7")
    with pytest.raises(ValueError, match=r"3x3.*5x5"):
        run(job)


def test_laplacian_kernels_differ(data: Path, tmp_path: Path) -> None:
    """``3x3`` and ``5x5`` give different blur values on the same images."""
    blur = {}
    for kernel in ("3x3", "5x5"):
        out = tmp_path / f"features_{kernel}.parquet"
        run(_job(data, out, features=["blur"], laplacian_kernel=kernel))
        blur[kernel] = pq.read_table(out).column("image_bytes_blur").to_pylist()

    assert blur["3x3"] != blur["5x5"]


def _luminosity(data: Path, out: Path, **settings: Any) -> list[float]:
    run(_job(data, out, features=["luminosity"], **settings))
    return pq.read_table(out).column("image_bytes_luminosity").to_pylist()


def test_luminosity_weights_apply_to_rgb_images(data: Path, tmp_path: Path) -> None:
    """On RGB images, ``bt601`` and ``bt709`` give different luminosity, with ``grayscale: true`` too."""
    bt601 = _luminosity(data, tmp_path / "bt601.parquet", luminosity_weights="bt601")
    bt709 = _luminosity(data, tmp_path / "bt709.parquet", luminosity_weights="bt709")
    gray_default = _luminosity(data, tmp_path / "gray.parquet", grayscale=True)
    gray_bt601 = _luminosity(data, tmp_path / "gray_bt601.parquet", grayscale=True, luminosity_weights="bt601")

    assert bt601 != bt709
    assert gray_bt601 != gray_default


def test_default_weights_are_bt709(data: Path, tmp_path: Path) -> None:
    """Without ``luminosity_weights``, the result equals ``bt709``, whatever ``grayscale``."""
    bt709 = _luminosity(data, tmp_path / "bt709.parquet", luminosity_weights="bt709")

    assert _luminosity(data, tmp_path / "default.parquet") == bt709
    assert _luminosity(data, tmp_path / "rgb.parquet", grayscale=False) == bt709


def test_clip_percentiles_stretch_each_image(data: Path, tmp_path: Path) -> None:
    """``clip_percentiles: [5, 95]``: every image's contrast grows (its levels are stretched to [0, 1])."""
    contrast = {}
    for name, settings in (("plain", {}), ("clipped", {"clip_percentiles": [5, 95]})):
        out = tmp_path / f"{name}.parquet"
        run(_job(data, out, features=["contrast"], **settings))
        contrast[name] = pq.read_table(out).column("image_bytes_contrast").to_pylist()

    assert all(c > p for c, p in zip(contrast["clipped"], contrast["plain"], strict=True))
