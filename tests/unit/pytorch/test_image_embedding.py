"""Unit tests for the ImageEmbeddingProcessor.

This module contains tests for the PyTorch-based image embedding processor,
including generated columns, fixed array building, device resolution,
extreme value handling, and feature computation with mocked models.
"""

from unittest.mock import MagicMock

from dqm_ml_core.models.global_ import ErrorsConfig, ImageErrorsConfig
from dqm_ml_pytorch.image_embedding import ImageEmbeddingProcessor
import numpy as np
import pyarrow as pa
import torch


class TestImageEmbeddingBuildFixedArray:
    """Tests for _build_fixed_array method."""

    def test_none_embedding_zero_fills(self):
        """Verify None embeddings are zero-filled to target dimension."""
        proc = ImageEmbeddingProcessor(
            name="test",
            config={"columns": {"input": ["img"]}},
        )
        embeddings = [None, np.array([1.0, 2.0])]
        result = proc._build_fixed_array(embeddings, 3)
        assert result.type == pa.list_(pa.float32(), 3)
        assert result.to_pylist() == [[0.0, 0.0, 0.0], [1.0, 2.0, 0.0]]

    def test_truncate_oversized(self):
        """Verify oversized embeddings are truncated to target dimension."""
        proc = ImageEmbeddingProcessor(
            name="test",
            config={"columns": {"input": ["img"]}},
        )
        embeddings = [np.array([1.0, 2.0, 3.0, 4.0])]
        result = proc._build_fixed_array(embeddings, 2)
        assert result.to_pylist() == [[1.0, 2.0]]

    def test_pad_undersized(self):
        """Verify undersized embeddings are zero-padded to target dimension."""
        proc = ImageEmbeddingProcessor(
            name="test",
            config={"columns": {"input": ["img"]}},
        )
        embeddings = [np.array([1.0])]
        result = proc._build_fixed_array(embeddings, 3)
        assert result.to_pylist() == [[1.0, 0.0, 0.0]]


class TestImageEmbeddingExtremeValues:
    """Tests for extreme parameter values in image embedding."""

    def test_build_fixed_array_embed_dim_zero(self) -> None:
        """Verify _compute_features_single_layer returns empty for zero embed dim."""
        proc = ImageEmbeddingProcessor(
            name="test",
            config={"columns": {"input": ["img"]}},
        )
        result = proc._compute_features_single_layer([])
        assert result == {}

    def test_build_fixed_array_all_none(self) -> None:
        """Verify _build_fixed_array handles all None embeddings."""
        proc = ImageEmbeddingProcessor(
            name="test",
            config={"columns": {"input": ["img"]}},
        )
        result = proc._build_fixed_array([None, None], 4)
        assert result.to_pylist() == [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]

    def test_compute_features_batch_size_one(self) -> None:
        """Verify compute_features works with batch_size=1."""
        proc = ImageEmbeddingProcessor(
            name="test",
            config={
                "columns": {"input": ["img"]},
                "infer": {"batch_size": 1},
                "model": {"arch": "resnet18"},
            },
        )
        proc._model_loaded = True
        proc.model = MagicMock()
        feat_ext = MagicMock()
        feat_ext.eval = MagicMock()
        feat_ext.return_value = {"features": torch.rand(1, 512, 1, 1)}
        proc.feature_extractor = feat_ext
        proc._load_image_tensors = MagicMock(return_value=[torch.rand(3, 224, 224)])
        batch = pa.RecordBatch.from_pydict({"img": pa.array([b"dummy"])})
        result = proc.compute_features(batch)
        assert result

    def test_compute_features_width_height_one(self) -> None:
        """Verify compute_features works with 1x1 image dimensions."""
        proc = ImageEmbeddingProcessor(
            name="test",
            config={
                "columns": {"input": ["img"]},
                "infer": {"width": 1, "height": 1},
                "model": {"arch": "resnet18"},
            },
        )
        proc._model_loaded = True
        proc.model = MagicMock()
        feat_ext = MagicMock()
        feat_ext.eval = MagicMock()
        feat_ext.return_value = {"features": torch.rand(1, 512, 1, 1)}
        proc.feature_extractor = feat_ext
        proc._load_image_tensors = MagicMock(return_value=[torch.rand(3, 1, 1)])
        batch = pa.RecordBatch.from_pydict({"img": pa.array([b"dummy"])})
        result = proc.compute_features(batch)
        assert result

    def test_compute_features_norm_std_zero(self) -> None:
        """Verify compute_features handles zero norm_std (no normalization)."""
        proc = ImageEmbeddingProcessor(
            name="test",
            config={
                "columns": {"input": ["img"]},
                "infer": {"norm_mean": [0, 0, 0], "norm_std": [0, 0, 0]},
                "model": {"arch": "resnet18"},
            },
        )
        proc._model_loaded = True
        proc.model = MagicMock()
        feat_ext = MagicMock()
        feat_ext.eval = MagicMock()
        feat_ext.return_value = {"features": torch.rand(1, 512, 1, 1)}
        proc.feature_extractor = feat_ext
        proc._load_image_tensors = MagicMock(return_value=[torch.rand(3, 224, 224)])
        batch = pa.RecordBatch.from_pydict({"img": pa.array([b"dummy"])})
        result = proc.compute_features(batch)
        assert result


class TestImageEmbeddingComputeFeatures:
    """Tests for compute_features method."""

    def test_no_matching_columns_logs_warning(self, caplog):
        """Verify warning logged when no input columns match batch."""
        proc = ImageEmbeddingProcessor(
            name="test",
            config={"columns": {"input": ["img"]}, "model": {"arch": "resnet18"}},
        )
        proc._model_loaded = True
        proc.model = MagicMock()
        proc.feature_extractor = MagicMock()
        proc.feature_extractor.eval = MagicMock()
        batch = pa.RecordBatch.from_pydict({"other_col": pa.array([1.0])})
        result = proc.compute_features(batch)
        assert result == {}
        assert "missing column 'img'" in caplog.text.lower()

    def test_missing_column_logs_warning(self, caplog):
        """Verify warning logged when one of multiple input columns is missing."""
        proc = ImageEmbeddingProcessor(
            name="test",
            config={"columns": {"input": ["img", "missing_col"]}, "model": {"arch": "resnet18"}},
        )
        proc._model_loaded = True
        proc.model = MagicMock()
        proc.feature_extractor = MagicMock()
        proc.feature_extractor.eval = MagicMock()
        proc.errors_config = ErrorsConfig(
            max_failure_rate=1.0, images=ImageErrorsConfig(on_unsupported_format="silent_fail")
        )
        batch = pa.RecordBatch.from_pydict({"img": pa.array([b"dummy"])})
        result = proc.compute_features(batch)
        assert result == {}
        assert "missing column" in caplog.text.lower()


class TestImageEmbeddingDecoderMode:
    """The decoder ``mode`` of a column is applied before the model transform."""

    @staticmethod
    def _png(mode: str, color: object) -> bytes:
        import io

        from PIL import Image

        buffer = io.BytesIO()
        Image.new(mode, (4, 4), color=color).save(buffer, format="PNG")
        return buffer.getvalue()

    def _processor(self) -> ImageEmbeddingProcessor:
        return ImageEmbeddingProcessor(
            name="test",
            config={
                "columns": {"input": ["img"]},
                "infer": {"width": 4, "height": 4, "norm_mean": [0.0, 0.0, 0.0], "norm_std": [1.0, 1.0, 1.0]},
            },
        )

    def test_mode_l_gives_three_equal_grey_channels(self) -> None:
        """A coloured image read with ``mode: L`` reaches the model as grey on 3 channels."""
        proc = self._processor()
        proc.use_decoders({"img": {"column": "img", "type": "image", "mode": "L"}})

        tensor = proc._load_single_tensor(self._png("RGB", (200, 30, 90)), 0, "img")

        assert tensor is not None
        assert tensor.shape[0] == 3
        assert torch.equal(tensor[0], tensor[1])
        assert torch.equal(tensor[1], tensor[2])
        assert round(float(tensor[0, 0, 0]) * 255) == 70  # BT.709 grey of (200, 30, 90); BT.601 gives 88

    def test_no_mode_keeps_colour(self) -> None:
        """Without a decoder mode, the colour channels differ."""
        proc = self._processor()

        tensor = proc._load_single_tensor(self._png("RGB", (200, 30, 90)), 0, "img")

        assert tensor is not None
        assert not torch.equal(tensor[0], tensor[1])

    def test_mode_rgb_on_grey_image(self) -> None:
        """A grey image read with ``mode: RGB`` gives 3 channels."""
        proc = self._processor()
        proc.use_decoders({"img": {"column": "img", "type": "image", "mode": "RGB"}})

        tensor = proc._load_single_tensor(self._png("L", 77), 0, "img")

        assert tensor is not None
        assert tensor.shape[0] == 3
