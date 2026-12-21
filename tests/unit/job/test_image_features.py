"""What the ``image_features`` settings do in a job.

- ``features`` lists the features computed (all four by default).
- ``batch_size`` caps the number of images decoded at once: a loader batch
  is worked through in groups of that size, with the same results. Larger
  than a loader's configured ``batch_size`` (its default when unset), the
  whole loader batch is used and a warning says so at startup; smaller
  batches from a filter or a split do not warn.
- ``laplacian_kernel`` is ``3x3`` or ``5x5``.
- ``luminosity_weights`` (BT.709 by default) converts every RGB image to
  gray, whatever ``grayscale``.
- ``clip_percentiles`` clips each image to its own percentiles, without
  stretching that range.
- ``normalize: true`` (the default) scales gray levels as gray / 255, the
  same for every image: a darker or flatter image shows in luminosity and
  contrast, and one saturated pixel does not rescale the image.
  ``normalize: false`` gives the same luminosity, contrast and entropy;
  blur is on 0-255, 65,025 times the value under ``true``.
"""

import io
import logging
from pathlib import Path
from typing import Any

from dqm_ml_images.visual_features import VisualFeaturesProcessor
from dqm_ml_job.cli import JobConfig, _build_job, _init_dataloaders, _init_interfaces, _resolve_compute_config, run
import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tests.utils.images import jpeg_bytes, write_images_parquet
import yaml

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


def _batch_size_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING and "batch_size" in r.getMessage() and "loader" in r.getMessage()
    ]


def test_batch_size_above_the_loader_batch_warns(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """``batch_size: 500`` above a loader batch of 100: whole loader batches, one warning naming both sizes."""
    sizes = _group_sizes(monkeypatch)

    with caplog.at_level(logging.WARNING):
        run(_job(data, tmp_path / "features.parquet", batch_size=500))

    assert sizes == [100, 20]
    warnings = _batch_size_warnings(caplog)
    assert len(warnings) == 1
    assert "500" in warnings[0]
    assert "100" in warnings[0]
    assert "'d'" in warnings[0]


def test_batch_size_above_the_default_loader_batch_warns(
    data: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A loader without ``batch_size`` is compared with its default, 10,000 rows."""
    config = _job(data, tmp_path / "features.parquet", batch_size=20_000)
    del config["dataloaders"]["loaders"][0]["batch_size"]

    with caplog.at_level(logging.WARNING):
        run(config)

    warnings = _batch_size_warnings(caplog)
    assert len(warnings) == 1
    assert "10000" in warnings[0]


def test_batch_size_below_the_loader_batch_does_not_warn(
    data: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """``batch_size: 16`` under a loader batch of 100: no warning, even on the last batch of 20 rows."""
    with caplog.at_level(logging.WARNING):
        run(_job(data, tmp_path / "features.parquet", batch_size=16))

    assert _batch_size_warnings(caplog) == []


def test_filter_and_split_do_not_warn(data: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """A filter and a split give loader batches smaller than ``batch_size``: no warning, the configuration is right."""
    table = pq.read_table(data)
    groups = pa.array(["abc"[i % 3] for i in range(ROWS)])
    pq.write_table(table.append_column("group", groups), data)
    config = _job(data, tmp_path / "features.parquet", batch_size=64)
    config["dataloaders"]["loaders"][0].update(
        {"filters": [{"column": "group", "values": ["a", "b"]}], "split": {"by": "group"}}
    )

    with caplog.at_level(logging.WARNING):
        run(config)

    assert _batch_size_warnings(caplog) == []


def test_full_story_example_does_not_warn(caplog: pytest.LogCaptureFixture) -> None:
    """The ``full_story`` example (loaders of 500 rows, filtered and split) builds without a batch_size warning."""
    pytest.importorskip("dqm_ml_pytorch")
    config = yaml.safe_load(Path("examples/config/scenario/full_story.yaml").read_text())
    validated = JobConfig.model_validate(config)

    with caplog.at_level(logging.WARNING):
        dataloaders = _init_dataloaders(validated, _resolve_compute_config(validated))
        processors, _ = _init_interfaces(validated)
        _build_job(validated, dataloaders, processors, {"features": None, "metrics": None, "gap": None})

    assert _batch_size_warnings(caplog) == []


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


def test_clip_percentiles_clip_without_stretching(data: Path, tmp_path: Path) -> None:
    """``clip_percentiles: [5, 95]``: every image's contrast shrinks (its levels are clipped, not stretched)."""
    contrast = {}
    for name, settings in (("plain", {}), ("clipped", {"clip_percentiles": [5, 95]})):
        out = tmp_path / f"{name}.parquet"
        run(_job(data, out, features=["contrast"], **settings))
        contrast[name] = pq.read_table(out).column("image_bytes_contrast").to_pylist()

    assert all(c < p for c, p in zip(contrast["clipped"], contrast["plain"], strict=True))


def _png(gray: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(gray.astype(np.uint8), mode="L").save(buffer, format="PNG")
    return buffer.getvalue()


def _gray_features(images: list[np.ndarray], tmp_path: Path, **settings: Any) -> dict[str, list[float]]:
    """The four features of lossless gray images, one row per image."""
    data = write_images_parquet(
        tmp_path / "gray.parquet", [_png(image) for image in images], id=list(range(len(images)))
    )
    out = tmp_path / "gray_features.parquet"
    run(_job(data, out, **settings))
    table = pq.read_table(out)
    return {f: table.column(f"image_bytes_{f}").to_pylist() for f in FEATURES}


def _noise(seed: int, high: int = 256) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, high, size=(64, 64))


def test_darker_flatter_images_change_luminosity_and_contrast(tmp_path: Path) -> None:
    """Under the default, a·I + b scales luminosity and contrast: a darker, flatter image shows."""
    image = _noise(0)
    darker = np.rint(0.5 * image + 10)

    features = _gray_features([image, darker], tmp_path)
    plain_lum, dark_lum = features["luminosity"]
    plain_con, dark_con = features["contrast"]

    assert dark_lum == pytest.approx(0.5 * plain_lum + 10 / 255, abs=0.005)
    assert dark_con == pytest.approx(0.5 * plain_con, abs=0.005)


def test_one_saturated_pixel_does_not_rescale_contrast(tmp_path: Path) -> None:
    """A dark image keeps its contrast when one pixel turns white: the scale is fixed, not the image's own range."""
    image = _noise(1, high=128)
    one_white = image.copy()
    one_white[0, 0] = 255

    contrast = _gray_features([image, one_white], tmp_path)["contrast"]

    assert contrast[1] == pytest.approx(contrast[0], rel=0.01)


def test_normalize_false_changes_only_the_blur_scale(tmp_path: Path) -> None:
    """``normalize: false`` gives the same luminosity, contrast and entropy; blur is 65,025 times larger."""
    images = [_noise(2), _noise(3, high=100)]
    (tmp_path / "true").mkdir()
    (tmp_path / "false").mkdir()
    scaled = _gray_features(images, tmp_path / "true", normalize=True)
    raw = _gray_features(images, tmp_path / "false", normalize=False)

    for feature in ("luminosity", "contrast", "entropy"):
        assert raw[feature] == pytest.approx(scaled[feature], rel=1e-5)
    assert raw["blur"] == pytest.approx([255**2 * b for b in scaled["blur"]], rel=1e-4)
