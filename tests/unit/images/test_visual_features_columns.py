"""Unit tests for VisualFeaturesProcessor column configuration.

Tests the _output_column_name logic via generated_features() for
prefix, suffix, and rename column modifiers.
"""

from dqm_ml_images.visual_features import VisualFeaturesProcessor
import numpy as np
from PIL import Image
import pyarrow as pa
import pytest

BASE_COLUMNS = ["img"]


def _make_processor(extra_config: dict | None = None) -> VisualFeaturesProcessor:
    """Create a VisualFeaturesProcessor with base config and optional overrides.

    Args:
        extra_config: Optional dictionary to merge into the processor config.

    Returns:
        Configured VisualFeaturesProcessor instance.
    """
    config = {"name": "test", "columns": {"input": BASE_COLUMNS}}
    if extra_config:
        cols = config.setdefault("columns", {})
        cols.update(extra_config)
    return VisualFeaturesProcessor(name="test", config=config)


def _make_processor_with_weights(
    weights_val: object,
    **proc_kwargs: object,
) -> VisualFeaturesProcessor:
    """Create a VisualFeaturesProcessor with luminosity_weights and optional config.

    Args:
        weights_val: Luminosity weights tuple (R, G, B) or None.
        **proc_kwargs: Additional config overrides passed to processor constructor.

    Returns:
        Configured VisualFeaturesProcessor instance.
    """
    config: dict[str, object] = {"name": "test", "columns": {"input": BASE_COLUMNS}}
    if weights_val is not None:
        config["luminosity_weights"] = weights_val
    config.update(proc_kwargs)
    return VisualFeaturesProcessor(name="test", config=config)


# --- Luminosity Weights Tests ---


def test_luminosity_weights_affects_pil_to_gray():
    """Verify weights affect PIL image grayscale conversion."""
    proc = _make_processor_with_weights(
        (1, 0, 0),
        grayscale=False,
        normalize=False,
    )
    img = Image.new("RGB", (2, 2), (10, 20, 30))
    result = proc._pil_to_gray(img)
    assert result.dtype == np.uint8
    assert (result == 10).all()


def test_luminosity_weights_affects_ndarray_to_gray():
    """Verify weights affect numpy array grayscale conversion."""
    proc = _make_processor_with_weights(
        (0, 1, 0),
        grayscale=False,
        normalize=False,
    )
    arr = np.full((2, 2, 3), [10, 20, 30], dtype=np.uint8)
    result = proc._ndarray_to_gray(arr)
    assert result.dtype == np.uint8
    assert (result == 20).all()


# --- VisualFeaturesProcessor Edge Cases ---


class TestVisualFeaturesEdgeCases:
    """Edge cases: empty/missing columns, 2D arrays, unsupported shapes, Laplacian, entropy, failed image."""

    def test_compute_features_missing_column_in_batch(self, caplog):
        """Verify compute_features returns empty dict when input column missing from batch.

        Args:
            caplog: Pytest fixture to capture log output.
        """
        proc = VisualFeaturesProcessor(name="test", config={"columns": {"input": ["img"]}})
        batch = pa.RecordBatch.from_pydict({"other": pa.array([1.0])})
        result = proc.compute_features(batch, {})
        assert result == {}

    def test_ndarray_to_gray_2d_input(self):
        """Verify 2D array input is handled correctly by _ndarray_to_gray."""
        proc = _make_processor()
        arr = np.array([[100, 200], [50, 150]], dtype=np.uint8)
        result = proc._ndarray_to_gray(arr)
        assert result.shape == (2, 2)
        assert result.dtype == np.float32
        assert np.allclose(result, arr / 255.0)

    def test_ndarray_to_gray_unsupported_shape_raises(self):
        """Verify _ndarray_to_gray raises ValueError for unsupported array shapes."""
        proc = _make_processor()
        arr = np.ones((2, 2, 5), dtype=np.uint8)
        with pytest.raises(ValueError, match="Unsupported ndarray shape"):
            proc._ndarray_to_gray(arr)

    def test_laplacian_5x5_kernel(self):
        """Verify 5x5 Laplacian kernel computes variance without error."""
        proc = VisualFeaturesProcessor(
            name="test",
            config={"columns": {"input": ["img"]}, "laplacian_kernel": "5x5"},
        )
        gray = np.array([[50, 100, 150], [100, 200, 250], [150, 250, 200]], dtype=np.uint8)
        result = proc._variance_of_laplacian(gray)
        assert result >= 0.0

    def test_entropy_non_normalized(self):
        """Verify entropy calculation works with non-normalized images."""
        proc = VisualFeaturesProcessor(
            name="test",
            config={"columns": {"input": ["img"]}, "normalize": False},
        )
        img = np.array([[100, 150], [200, 250]], dtype=np.uint8)
        result = proc._entropy(img)
        assert result >= 0.0

    @pytest.mark.parametrize("normalize", [True, False])
    def test_entropy_in_bits(self, normalize: bool) -> None:
        """Entropy is in bits: 8 when the 256 gray levels are equally frequent, 1 for two halves."""
        proc = VisualFeaturesProcessor(name="test", config={"columns": {"input": ["img"]}, "normalize": normalize})
        every_level = np.arange(256, dtype=np.uint8).reshape(16, 16)
        two_levels = np.array([[0, 255], [0, 255]], dtype=np.uint8)
        if normalize:
            every_level, two_levels = proc._to_float01(every_level), proc._to_float01(two_levels)
        assert proc._entropy(every_level) == pytest.approx(8.0)
        assert proc._entropy(two_levels) == pytest.approx(1.0)

    def test_entropy_zero_histogram(self):
        """Verify entropy returns 0.0 for zero histogram (all same values)."""
        proc = _make_processor()
        img = np.zeros((2, 2), dtype=np.float32)
        result = proc._entropy(img)
        assert result == pytest.approx(0.0)

    def test_compute_scalar_feature_failed_image(self, caplog):
        """Verify _compute_scalar_feature returns NaN for failed image processing.

        Args:
            caplog: Pytest fixture to capture log output.
        """
        proc = _make_processor()
        result = proc._compute_scalar_feature([None], np.mean, True)
        assert np.isnan(result.to_pylist()[0])


# --- VisualFeaturesProcessor Extreme Values Tests ---


class TestVisualFeaturesExtremeValues:
    """Tests for extreme value handling and edge case behavior in visual features processing."""

    @pytest.mark.parametrize("kernel", ["3x3", "5x5"])
    @pytest.mark.parametrize("shape", [(3, 3), (10, 10), (64, 48), (512, 512)])
    @pytest.mark.parametrize("level", [0, 64, 128, 200, 255])
    def test_flat_image_has_no_blur(self, kernel: str, shape: tuple[int, int], level: int) -> None:
        """A flat image has blur 0 whatever its size and gray level: the border adds nothing."""
        proc = VisualFeaturesProcessor(
            name="test",
            config={"columns": {"input": ["img"]}, "laplacian_kernel": kernel},
        )
        gray = np.full(shape, level, dtype=np.uint8)
        assert proc._variance_of_laplacian(gray) == 0.0

    @pytest.mark.parametrize(
        ("kernel", "stencil"),
        [
            ("3x3", [[0, 1, 0], [1, -4, 1], [0, 1, 0]]),
            (
                "5x5",
                [
                    [0, 0, -1, 0, 0],
                    [0, -1, -2, -1, 0],
                    [-1, -2, 16, -2, -1],
                    [0, -1, -2, -1, 0],
                    [0, 0, -1, 0, 0],
                ],
            ),
        ],
    )
    def test_blur_mirrors_the_border_as_opencv(self, kernel: str, stencil: list[list[int]]) -> None:
        """The border is reflected about the edge pixel, without repeating it (OpenCV's BORDER_REFLECT_101)."""
        gray = np.array([[10, 20, 30, 40], [50, 60, 70, 80], [90, 100, 110, 125], [5, 15, 25, 35]], dtype=np.float32)
        weights = np.array(stencil, dtype=np.float64)
        radius = weights.shape[0] // 2
        rows, cols = gray.shape

        def reflect_101(i: int, n: int) -> int:
            # ... 2 1 | 0 1 2 3 | 2 1 ...: the edge pixel is not repeated
            return -i if i < 0 else 2 * (n - 1) - i if i >= n else i

        lap = np.zeros(gray.shape)
        for r in range(rows):
            for c in range(cols):
                for dr in range(-radius, radius + 1):
                    for dc in range(-radius, radius + 1):
                        pixel = gray[reflect_101(r + dr, rows), reflect_101(c + dc, cols)]
                        lap[r, c] += weights[dr + radius, dc + radius] * pixel
        # the 3x3 corner by hand: 20 + 50 (neighbours) + 20 + 50 (their mirrors) - 4 * 10
        if kernel == "3x3":
            assert lap[0, 0] == 100.0

        proc = VisualFeaturesProcessor(
            name="test",
            config={"columns": {"input": ["img"]}, "laplacian_kernel": kernel},
        )
        assert proc._variance_of_laplacian(gray) == pytest.approx(float(np.var(lap)), rel=1e-6)

    def test_single_pixel_image_3x3_kernel(self) -> None:
        """Verify single pixel image works with 3x3 Laplacian kernel."""
        proc = _make_processor()
        gray = np.array([[50]], dtype=np.uint8)
        result = proc._variance_of_laplacian(gray)
        assert result >= 0.0
        assert np.isfinite(result)

    def test_single_pixel_image_5x5_kernel(self) -> None:
        """Verify single pixel image works with 5x5 Laplacian kernel."""
        proc = VisualFeaturesProcessor(
            name="test",
            config={"columns": {"input": ["img"]}, "laplacian_kernel": "5x5"},
        )
        gray = np.array([[50]], dtype=np.uint8)
        result = proc._variance_of_laplacian(gray)
        assert result >= 0.0
        assert np.isfinite(result)

    def test_entropy_bins_one(self) -> None:
        """Verify entropy returns 0.0 when histogram has only one bin."""
        proc = VisualFeaturesProcessor(
            name="test",
            config={"columns": {"input": ["img"]}, "histogram": {"bins": 1}},
        )
        img = np.zeros((4, 4), dtype=np.uint8)
        result = proc._entropy(img)
        assert result == pytest.approx(0.0)

    def test_entropy_bins_two(self) -> None:
        """Verify entropy works with two histogram bins."""
        proc = VisualFeaturesProcessor(
            name="test",
            config={"columns": {"input": ["img"]}, "histogram": {"bins": 2}},
        )
        img = np.zeros((4, 4), dtype=np.uint8)
        result = proc._entropy(img)
        assert result >= 0.0

    def test_clip_percentiles_equal_returns_unchanged(self) -> None:
        """Verify clipping with equal percentiles returns unchanged array."""
        proc = VisualFeaturesProcessor(
            name="test",
            config={"columns": {"input": ["img"]}, "clip_percentiles": [50, 50]},
        )
        gray = np.array([[100.0, 150.0], [200.0, 250.0]], dtype=np.float32)
        result = proc._apply_clip(gray)
        assert result.dtype == np.float32
        assert np.array_equal(result, gray)

    def test_entropy_non_normalized_all_zeros(self) -> None:
        """Verify entropy returns 0.0 for all-zero non-normalized image."""
        proc = VisualFeaturesProcessor(
            name="test",
            config={"columns": {"input": ["img"]}, "normalize": False},
        )
        img = np.zeros((4, 4), dtype=np.uint8)
        result = proc._entropy(img)
        assert result == pytest.approx(0.0)

    def test_entropy_non_normalized_all_255(self) -> None:
        """Verify entropy returns 0.0 for all-255 non-normalized image."""
        proc = VisualFeaturesProcessor(
            name="test",
            config={"columns": {"input": ["img"]}, "normalize": False},
        )
        img = np.full((4, 4), 255, dtype=np.uint8)
        result = proc._entropy(img)
        assert result == pytest.approx(0.0)

    def test_variance_of_laplacian_all_zeros(self) -> None:
        """Verify variance of Laplacian returns 0.0 for all-zero image."""
        proc = _make_processor()
        gray = np.zeros((10, 10), dtype=np.uint8)
        result = proc._variance_of_laplacian(gray)
        assert result == pytest.approx(0.0)

    def test_to_float01_divides_by_255(self) -> None:
        """``_to_float01`` is gray / 255, whatever the image's own extremes: a flat image keeps its level."""
        flat = np.full((4, 4), 100, dtype=np.uint8)
        assert np.allclose(VisualFeaturesProcessor._to_float01(flat), 100 / 255)
        narrow = np.array([[51, 102], [153, 204]], dtype=np.uint8)
        assert np.allclose(VisualFeaturesProcessor._to_float01(narrow), [[0.2, 0.4], [0.6, 0.8]])
