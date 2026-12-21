"""Visual feature extraction processor for image quality assessment.

This module contains the VisualFeaturesProcessor class that extracts
visual quality features from images including luminosity, contrast,
blur, and entropy.
"""

import io
import logging
from typing import Any

from dqm_ml_core import FeaturesProcessor
from dqm_ml_core.api.features_processor import apply_decoder_mode
from dqm_ml_core.models.columns import ColumnsConfig
from dqm_ml_core.models.processors import _LUMINOSITY_STANDARDS, ImageFeaturesProcessorConfig
import numpy as np
from PIL import Image
import pyarrow as pa
from scipy import ndimage

# COMPATIBILITY : from typing import Any, override # When support of 3.11 will be removed
from typing_extensions import override

logger = logging.getLogger(__name__)

_GRAY_MODES = ("1", "L", "LA", "La", "I", "I;16", "I;16B", "I;16L", "F")
"""PIL modes holding one luminance channel: used as they are, without weights."""


class VisualFeaturesProcessor(FeaturesProcessor):
    """Computes basic image quality features per sample.

    Features:
      - Luminosity: Mean intensity of the image. By default, it is the
        average gray level mapped to the [0, 1] range.
      - Contrast: RMS contrast, calculated as the standard deviation of
        the gray level intensities, mapped to the [0, 1] range.
      - Blur: Measured as the variance of the Laplacian of the image. A
        higher value indicates more edges and higher sharpness.
      - Entropy: Shannon entropy of the image's grayscale histogram.
        Measures the information content or complexity.

    This processor operates purely at the feature extraction level
    (per-sample).
    """

    DEFAULT_OUTPUTS: dict[str, str] = {
        "luminosity": "luminosity",
        "contrast": "contrast",
        "blur": "blur",
        "entropy": "entropy",
    }

    output_features: dict[str, str]

    def __init__(self, name: str = "image_features", config: dict[str, Any] | None = None) -> None:
        """Initialize the visual features processor.

        Args:
            name: Unique name of the processor instance.
            config: Configuration dictionary containing:
                - input_columns: List containing the image column name.
                - output_features: Mapping of feature names to column names.
                - luminosity_weights: RGB weights of the grayscale conversion (BT.709 by default).
                - normalize: Whether to normalize pixel values to [0, 1].
                - entropy_bins: Number of bins for entropy calculation.
                - clip_percentiles: Tuple of (low, high) percentiles.
                - laplacian_kernel: Laplacian kernel size ('3x3' or '5x5').
                - features: Features to compute (all four by default).
                - batch_size: Images decoded at once inside a loader batch.
        """
        super().__init__(name, config)

        self.columns_config: ColumnsConfig | None = None
        raw_columns = self.config.get("columns")
        if isinstance(raw_columns, dict):
            self.columns_config = ColumnsConfig.model_validate(raw_columns)

        cfg = ImageFeaturesProcessorConfig.model_validate({**self.config, "name": self.name})

        self._configure_columns(cfg)
        self._configure_params(cfg)
        self._validate_output_features()

    def _configure_columns(self, cfg: ImageFeaturesProcessorConfig) -> None:
        """Configure input and output columns.

        Args:
            cfg: Configuration dictionary.
        """
        if not hasattr(self, "output_features") or not self.output_features:
            self.output_features = self.DEFAULT_OUTPUTS.copy()

    def _configure_params(self, cfg: ImageFeaturesProcessorConfig) -> None:
        """Configure processing parameters.

        Args:
            cfg: Configuration dictionary.
        """
        self.normalize: bool = cfg.normalize
        self.entropy_bins: int = cfg.histogram.bins if cfg.histogram else 256
        self.clip_percentiles = cfg.clip_percentiles
        self.laplacian_kernel: str = cfg.laplacian_kernel
        self.features: list[str] = list(cfg.features)
        self.batch_size: int = cfg.batch_size
        self._batch_size_checked = False
        raw = cfg.luminosity_weights
        if isinstance(raw, str):
            self._luminosity_weights = _LUMINOSITY_STANDARDS[raw]
        else:
            self._luminosity_weights = raw if raw is not None else _LUMINOSITY_STANDARDS["bt709"]

    def _validate_output_features(self) -> None:
        """Validate and populate default output features configuration.

        Ensures output_features is a dict and fills in missing feature keys
        with defaults.

        Raises:
            ValueError: If output_features is not a dictionary.
        """
        if not isinstance(self.output_features, dict):
            raise ValueError(f"[{self.name}] 'output_features' must be a dict of metric->column_name")
        for k in ("luminosity", "contrast", "blur", "entropy"):
            if k not in self.output_features:
                self.output_features[k] = self.DEFAULT_OUTPUTS[k]

    def _apply_clip_and_normalize(self, gray: np.ndarray) -> np.ndarray:
        """Apply percentile clipping and optional normalization to a grayscale array.

        Args:
            gray: Input grayscale array.

        Returns:
            Clipped and optionally normalized array.
        """
        if self.clip_percentiles is None:
            return gray
        p_lo, p_hi = self.clip_percentiles
        lo = np.percentile(gray, p_lo)
        hi = np.percentile(gray, p_hi)
        if hi <= lo:
            return gray
        gray = np.clip(gray, lo, hi)
        if self.normalize:
            gray = (gray - lo) / max(1e-12, (hi - lo))
        return gray

    def _process_single_image(self, idx: int, v: Any, column: str = "") -> np.ndarray | None:
        """Convert a raw image value to a grayscale numpy array, applying clipping.

        A null value (no image, or a read failure the loader already
        handled) is skipped without counting as a failure.

        Args:
            idx: Position index for error logging.
            v: Raw image value (bytes, PIL Image, or ndarray).
            column: Input column, whose decoder ``mode`` (if any) is applied.

        Returns:
            Grayscale numpy array or None if processing fails.
        """
        if v is None:
            return None
        return self._process_image(
            idx,
            lambda: apply_decoder_mode(self._decode_image(v), self._decoder_mode(column)),
            lambda decoded: self._apply_clip_and_normalize(self._to_gray(decoded)),
        )

    @staticmethod
    def _compute_scalar_feature(
        gray_images: list[np.ndarray | None],
        func: Any,
        normalize: bool,
    ) -> pa.Array:
        """Compute a per-image scalar feature using a given function.

        Args:
            gray_images: List of grayscale image arrays (or None for failed images).
            func: Callable that takes a grayscale array and returns a scalar.
            normalize: Whether pixel values are normalized to [0, 1].

        Returns:
            PyArrow array of feature values.
        """
        values = []
        for gray in gray_images:
            if gray is not None:
                values.append(float(func(gray if normalize else gray / 255.0)))
            else:
                values.append(float("nan"))
        return pa.array(values, type=pa.float32())

    def _output_column_name(self, col: str, feature_key: str) -> str:
        """Generate output column name for a feature with rename/prefix/suffix.

        Args:
            col: Input column name.
            feature_key: Feature key (luminosity, contrast, blur, entropy).

        Returns:
            Fully qualified output column name with rename, prefix, and suffix applied.
        """
        name = self.output_features.get(feature_key, feature_key)
        if self.columns_config and self.columns_config.rename:
            for r in self.columns_config.rename:
                if r.from_ == feature_key:
                    name = r.to
                    break
        return super()._resolve_output_name(col, name)

    @override
    def generated_features(self) -> list[str]:
        """Return list of feature column names this processor will generate.

        Combines each input column with each listed feature (``features``)
        applying column modifiers (prefix, suffix, rename).
        Columns matched by a pattern are known once a batch is read: only the
        columns written by name are listed here.

        Returns:
            List of output feature column names.
        """
        return self.generated_columns_in([])

    @override
    def generated_columns_in(self, available: list[str]) -> list[str]:
        """Return the feature column names, the input patterns matched against ``available``.

        Args:
            available: The columns the input patterns are matched against.

        Returns:
            List of output feature column names.
        """
        return [self._output_column_name(col, fk) for col in self.resolve_input(available) for fk in self.features]

    def _warn_if_batch_size_above(self, rows: int) -> None:
        """Warn once when ``batch_size`` exceeds the first loader batch: that batch is processed whole."""
        if self._batch_size_checked:
            return
        self._batch_size_checked = True
        if self.batch_size > rows:
            logger.warning(
                "[%s] batch_size %d is larger than the loader batch (%d rows): each loader batch is "
                "processed whole; set the loader batch_size to process more images at once",
                self.name,
                self.batch_size,
                rows,
            )

    def _compute_group(self, values: list[Any], offset: int, column: str = "") -> dict[str, pa.Array]:
        """Decode a group of images and compute the listed features.

        Args:
            values: Raw image values of the group.
            offset: Position of the group's first image in the loader batch, for the log.
            column: Input column the values come from.

        Returns:
            One float32 array per listed feature.
        """
        gray_images = [self._process_single_image(offset + i, v, column) for i, v in enumerate(values)]
        arrays: dict[str, pa.Array] = {}
        for fk in self.features:
            if fk == "blur":
                arrays[fk] = self._compute_scalar_feature(gray_images, self._variance_of_laplacian, True)
            elif fk == "entropy":
                arrays[fk] = self._compute_scalar_feature(gray_images, self._entropy, True)
            else:
                func = np.mean if fk == "luminosity" else np.std
                arrays[fk] = self._compute_scalar_feature(gray_images, func, self.normalize)
        return arrays

    @override
    def compute_features(
        self,
        batch: pa.RecordBatch,
        prev_features: dict[str, pa.Array] | None = None,
    ) -> dict[str, pa.Array]:
        """Compute per-sample image features for all configured input columns.

        Args:
            batch: Input batch of data containing image columns.
            prev_features: Previously computed features (not used in this processor).

        Returns:
            Dictionary mapping feature names to their computed values.
        """
        result: dict[str, pa.Array] = {}
        for image_column in self.resolve_input(batch.schema.names):
            if image_column not in batch.schema.names:
                logger.warning(f"[{self.name}] column '{image_column}' not found in batch")
                continue

            values = batch.column(image_column).to_pylist()
            self._warn_if_batch_size_above(len(values))
            groups = [
                self._compute_group(values[start : start + self.batch_size], start, image_column)
                for start in range(0, len(values), self.batch_size)
            ]
            for fk in self.features:
                arrays = [group[fk] for group in groups]
                arr = pa.concat_arrays(arrays) if arrays else pa.array([], type=pa.float32())
                result[self._output_column_name(image_column, fk)] = arr

        self._check_failure_rate()
        return result

    @override
    def reset(self) -> None:
        """Reset processor state for new processing run.

        Resets failure counters and total count for fresh processing.
        """
        self._failure_count = 0
        self._total_count = 0

    # --- helpers --------------------------------------------------------------

    @staticmethod
    def _decode_image(image_data: Any) -> Image.Image | np.ndarray:
        """Open and decode an image value (PIL Image, encoded bytes or numpy array).

        Args:
            image_data: Input data.

        Returns:
            The decoded image.
        """
        if isinstance(image_data, (Image.Image, np.ndarray)):
            return image_data
        if isinstance(image_data, (bytes, bytearray)):
            img = Image.open(io.BytesIO(image_data))
            img.load()
            return img
        raise ValueError(f"Unsupported type for image input: {type(image_data)}")

    def _to_gray(self, decoded: Image.Image | np.ndarray) -> np.ndarray:
        """Convert a decoded image to a 2D grayscale numpy array.

        If `self.normalize` is True, returns float32 in [0,1].
        Otherwise returns uint8 [0,255].

        Args:
            decoded: Decoded image.

        Returns:
            2D grayscale array.
        """
        if isinstance(decoded, np.ndarray):
            return self._ndarray_to_gray(decoded)
        return self._pil_to_gray(decoded)

    def _pil_to_gray(self, img: Image.Image) -> np.ndarray:
        """Convert a PIL Image to a 2D grayscale numpy array.

        Args:
            img: PIL Image to convert.

        Returns:
            2D grayscale array.
        """
        if img.mode in _GRAY_MODES:
            return self._finish_gray(np.asarray(img.convert("L")))
        return self._finish_gray(self._weighted_gray(np.asarray(img.convert("RGB"))))

    def _ndarray_to_gray(self, arr: np.ndarray) -> np.ndarray:
        """Convert a numpy image array to 2D grayscale.

        Args:
            arr: Input array (2D gray, 3D RGB/RGBA).

        Returns:
            2D grayscale array.

        Raises:
            ValueError: If the shape is unsupported.
        """
        if arr.ndim == 2:
            return self._to_float01(arr) if self.normalize else arr.astype(np.uint8)
        if arr.ndim == 3 and arr.shape[2] in (3, 4):
            return self._finish_gray(self._weighted_gray(arr[..., :3]))
        raise ValueError(f"Unsupported ndarray shape {arr.shape}")

    def _weighted_gray(self, rgb: np.ndarray) -> np.ndarray:
        """Return the 8-bit luminosity of an RGB array: ``luminosity_weights`` in float32, then rounded."""
        rgb = rgb.astype(np.float32)
        r, g, b = self._luminosity_weights
        gray = r * rgb[..., 0] + g * rgb[..., 1] + b * rgb[..., 2]
        return np.clip(np.rint(gray), 0, 255).astype(np.uint8)

    def _finish_gray(self, gray: np.ndarray) -> np.ndarray:
        """Return an 8-bit grayscale array, scaled to [0, 1] with ``normalize``."""
        return self._to_float01(gray) if self.normalize else gray

    @staticmethod
    def _to_float01(arr: np.ndarray) -> np.ndarray:
        """Normalize array to [0, 1] range using min-max scaling.

        Args:
            arr: Input numpy array.

        Returns:
            Normalized array with float32 values in [0, 1].
        """
        arr = arr.astype(np.float32)
        vmin, vmax = float(arr.min()), float(arr.max())
        arr = (arr - vmin) / (vmax - vmin) if vmax > vmin else np.zeros_like(arr, dtype=np.float32)
        return arr

    def _variance_of_laplacian(self, gray: np.ndarray) -> float:
        """Variance of Laplacian as a blur metric.

        The image is mirrored about its edge pixels (OpenCV's
        ``BORDER_REFLECT_101``): a flat image has blur 0 whatever its size
        and brightness.

        Args:
            gray: Grayscale image array.

        Returns:
            Variance of Laplacian (higher values indicate
            more edges/sharpness).
        """
        gray = gray.astype(np.float32)
        if self.laplacian_kernel == "5x5":
            kernel = np.array(
                [
                    [0, 0, -1, 0, 0],
                    [0, -1, -2, -1, 0],
                    [-1, -2, 16, -2, -1],
                    [0, -1, -2, -1, 0],
                    [0, 0, -1, 0, 0],
                ],
                dtype=np.float32,
            )
        else:
            kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)

        lap = ndimage.convolve(gray, kernel, mode="mirror")
        return float(np.var(lap))

    def _entropy(self, gray: np.ndarray) -> float:
        """Shannon entropy of the gray histogram (natural log).

        Args:
            gray: Grayscale image array.

        Returns:
            Shannon entropy value. Returns NaN if histogram sum is zero.
        """
        if self.normalize:
            # histogram on [0,1]
            hist, _ = np.histogram(gray, bins=self.entropy_bins, range=(0.0, 1.0))
        else:
            # uint8 range
            hist, _ = np.histogram(gray, bins=min(256, self.entropy_bins), range=(0, 255))
        prob = hist.astype(np.float64)
        total = prob.sum()
        if total <= 0:
            return float("nan")
        prob /= total
        # avoid log(0)
        prob = prob[prob > 0]
        return float(-(prob * np.log(prob)).sum())
