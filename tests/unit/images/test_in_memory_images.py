"""Unit tests for processors operating on in-memory decoded images."""

import io

from dqm_ml_images.visual_features import VisualFeaturesProcessor
import numpy as np
from PIL import Image
import pyarrow as pa


class _FakeColumn:
    def __init__(self, values):
        self._values = values

    def to_pylist(self):
        return list(self._values)


class _FakeBatch:
    def __init__(self, values):
        self.schema = type("Schema", (), {"names": ["image"]})()
        self._values = values

    def column(self, name):
        return _FakeColumn(self._values)


def _make_batch(values):
    if all(isinstance(v, (bytes, bytearray, type(None))) for v in values):
        return pa.RecordBatch.from_arrays([pa.array(values)], names=["image"])
    return _FakeBatch(values)


def test_visual_features_accepts_bytes_without_storage_config():
    """Verify visual features works with decoded image bytes and no storage config."""
    processor = VisualFeaturesProcessor(name="visual_features", config={"columns": {"input": ["image"]}})
    image = Image.new("RGB", (4, 4), color=(10, 20, 30))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    values = [buffer.getvalue(), None]
    result = processor.compute_features(_make_batch(values), None)
    assert "image_luminosity" in result
    assert len(result["image_luminosity"]) == 2


def test_visual_features_accepts_numpy_without_storage_config():
    """Verify visual features works with decoded NumPy images and no storage config."""
    processor = VisualFeaturesProcessor(name="visual_features", config={"columns": {"input": ["image"]}})
    array = np.zeros((4, 4, 3), dtype=np.uint8)
    array[:, :, 0] = 128
    values = [array]
    result = processor.compute_features(_make_batch(values), None)
    assert "image_luminosity" in result
    assert len(result["image_luminosity"]) == 1


def _coloured_noise_png() -> bytes:
    rng = np.random.default_rng(0)
    image = Image.fromarray(rng.integers(0, 256, size=(8, 8, 3), dtype=np.uint8), mode="RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_decoder_mode_l_is_bt709_grey():
    """``mode: L`` gives the same grey as image_features' own BT.709 conversion, not the BT.601 of ``convert("L")``."""
    png = _coloured_noise_png()
    config = {"columns": {"input": ["image"]}, "features": ["luminosity"], "normalize": False}
    plain = VisualFeaturesProcessor(name="plain", config=config)
    grey = VisualFeaturesProcessor(name="grey", config=config)
    grey.use_decoders({"image": {"column": "image", "type": "image", "mode": "L"}})

    plain_value = plain.compute_features(_make_batch([png]), None)["image_luminosity"][0].as_py()
    grey_value = grey.compute_features(_make_batch([png]), None)["image_luminosity"][0].as_py()
    bt601_value = float(np.asarray(Image.open(io.BytesIO(png)).convert("L"), dtype=np.float64).mean())

    assert abs(grey_value - plain_value) < 0.5
    assert abs(grey_value - bt601_value) > 1


def test_decoder_mode_rgb_on_grey_image():
    """``mode: RGB`` turns a grey image into 3 channels before image_features reads it."""
    from dqm_ml_core.api.features_processor import apply_decoder_mode

    grey = Image.new("L", (4, 4), color=77)

    rgb = apply_decoder_mode(grey, "RGB")

    assert rgb.mode == "RGB"
    assert np.asarray(rgb).shape == (4, 4, 3)
    assert apply_decoder_mode(grey, "L").getpixel((0, 0)) == 77
