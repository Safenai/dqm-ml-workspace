"""Image embedding processor using pre-trained deep learning models.

This module contains the ImageEmbeddingProcessor class that extracts
high-dimensional embeddings from images using PyTorch and torchvision
pre-trained models.
"""

from __future__ import annotations

import io
import logging
from typing import Any
import warnings

from dqm_ml_core import FeaturesProcessor
from dqm_ml_core.api.features_processor import apply_decoder_mode
from dqm_ml_core.models.columns import ColumnsConfig
from dqm_ml_core.models.processors import FeaturesEmbeddingsProcessorConfig
import numpy as np
from PIL import Image
import pyarrow as pa
import torch
import torchvision
from torchvision import transforms
from torchvision.models.feature_extraction import create_feature_extractor

# COMPATIBILITY : from typing import Any, override # When support of 3.11 will be removed
from typing_extensions import override

from dqm_ml_pytorch.devices import resolve_device

logger = logging.getLogger(__name__)


class ImageEmbeddingProcessor(FeaturesProcessor):
    """Computes high-dimensional latent vectors (embeddings) for images using deep learning models.

    This processor uses PyTorch and Torchvision to:
    1. Load images from bytes or file paths.
    2. Preprocess images (resize, normalize) for the selected model.
    3. Run batch inference using a pre-trained model (e.g., ResNet, ViT).
    4. Extract features from a specific layer (e.g., 'avgpool').

    The resulting embeddings are stored as a `FixedSizeListArray`
    in the features.
    """

    def __init__(
        self,
        name: str = "image_embedding",
        config: dict[str, Any] | None = None,
    ):
        """Initialize the image embedding processor.

        Args:
            name: Unique name of the processor instance.
            config: Configuration dictionary containing:
                - infer:
                    - width, height: Input resolution for the model (default: 224x224).
                    - batch_size: Number of images per inference pass (default: 32).
                    - norm_mean, norm_std: Preprocessing normalization stats.
                - model:
                    - arch: Torchvision model name (default: "resnet18").
                    - n_layer_feature: Target layer for feature extraction (default: "avgpool").
                    - device: Execution device, "cpu" or "cuda" (default: "cpu").
        """
        super().__init__(name, config)

        self.columns_config: ColumnsConfig | None = None
        raw_columns = self.config.get("columns")
        if isinstance(raw_columns, dict):
            self.columns_config = ColumnsConfig.model_validate(raw_columns)

        cfg = FeaturesEmbeddingsProcessorConfig.model_validate({**self.config, "name": self.name})

        self.size: tuple[int, int] = (cfg.infer.width, cfg.infer.height)
        self.batch_size: int = cfg.infer.batch_size
        self.arch: str = cfg.model.arch
        n_layer_feature = cfg.model.n_layer_feature

        # Multi-layer support for CMD: n_layer_feature can be a list
        if isinstance(n_layer_feature, list):
            self.multi_layer = True
            self.target_layers: list[str] = n_layer_feature
            self.target_layer: Any = n_layer_feature
            self._embed_dims: dict[str, int] = {}
        else:
            self.multi_layer = False
            self.target_layer = n_layer_feature
            self._embed_dim: int | None = None

        # Build transform (fast, no model needed)
        safe_std = [s if s != 0 else 1e-12 for s in cfg.infer.norm_std]
        self.transform = transforms.Compose(
            [
                transforms.Resize(self.size),
                transforms.ToTensor(),
                transforms.Normalize(mean=cfg.infer.norm_mean, std=safe_std),
            ]
        )

        # Model and extractor — loaded lazily by _ensure_model_loaded()
        self.model: Any = None
        self.feature_extractor: Any = None
        self.device = "cpu"
        self._model_loaded = False

    def _ensure_model_loaded(self) -> None:
        """Load the PyTorch model and create the feature extractor.

        This is deferred from ``__init__`` because:
        - Model loading is expensive (download + GPU allocation).
        - ``compute_device`` is injected by DatasetJob after __init__.
        """
        if self._model_loaded:
            return
        self.device = self.target_device()
        self.model = self._load_model(self.arch, self.device)
        self.feature_extractor = self._make_extractor(self.model, self.target_layer)
        self._model_loaded = True

    def target_device(self) -> str:
        """The model's device: ``model.device`` unless ``auto``, else the job's ``compute.device``."""
        cfg = FeaturesEmbeddingsProcessorConfig.model_validate({**self.config, "name": self.name})
        if cfg.model.device != "auto":
            return cfg.model.device
        return resolve_device(self.compute_device)

    def check_config(self) -> None:
        """Validate configuration and load model.

        Kept for backward compatibility. Delegates to ``_ensure_model_loaded``.
        """
        self._ensure_model_loaded()

    @override
    def needed_columns(self) -> list[str]:
        """Return the list of columns required for image embedding extraction.

        Returns:
            List of input column names.
        """
        return self.input_columns or []

    def _output_column_name(self, col: str, base: str) -> str:
        """Generate output column name with prefix and suffix.

        Args:
            col: Input column name.
            base: Base feature name (e.g., "embedding", "emb_layer1").

        Returns:
            Fully qualified output column name with prefix and suffix applied.
        """
        return super()._resolve_output_name(col, base)

    @override
    def generated_columns(self) -> list[str]:
        """Return the list of columns generated by this processor.

        For multi-layer mode, returns one column per layer per input column.
        For single-layer mode, returns one embedding column per input column.

        Returns:
            A list of column names.
        """
        return self.generated_columns_in([])

    @override
    def generated_columns_in(self, available: list[str]) -> list[str]:
        """Return the columns generated by this processor, its input patterns matched against ``available``.

        Args:
            available: The columns the input patterns are matched against.

        Returns:
            A list of column names.
        """
        cols: list[str] = []
        for col in self.resolve_input(available):
            if getattr(self, "multi_layer", False):
                for layer in self.target_layers:
                    layer_base = f"emb_{layer.replace('.', '_')}"
                    cols.append(self._output_column_name(col, layer_base))
                    cols.append(self._output_column_name(col, f"{layer_base}_channels"))
            else:
                cols.append(self._output_column_name(col, "embedding"))
        return cols

    @staticmethod
    def _decode_image(image_data: Any) -> Image.Image:
        """Open and decode an image value (PIL Image, encoded bytes or numpy array).

        Path-based loading is handled by the loader layer; this method only
        deals with in-memory data.
        """
        if isinstance(image_data, Image.Image):
            return image_data
        if isinstance(image_data, np.ndarray):
            return Image.fromarray(image_data)
        if isinstance(image_data, (bytes, bytearray)):
            image = Image.open(io.BytesIO(image_data))
            image.load()
            return image
        raise ValueError(f"Unsupported image data type: {type(image_data)}")

    def _load_single_tensor(self, image_data: Any, idx: int, column: str = "") -> torch.Tensor | None:
        """Load, transform, and return a single image tensor (or None on failure).

        A null value (no image, or a read failure the loader already
        handled) is skipped without counting as a failure. The decoder
        ``mode`` of ``column`` is applied first: an ``L`` image is then
        repeated over the 3 channels.
        """
        if image_data is None:
            return None
        return self._process_image(
            idx,
            lambda: apply_decoder_mode(self._decode_image(image_data), self._decoder_mode(column)),
            lambda image: self.transform(image.convert("RGB")),
        )

    def _load_image_tensors(self, image_values: list[Any], column: str = "") -> list[torch.Tensor | None]:
        """Load and transform images from a list of raw image values (bytes; the loaders read the files).

        Args:
            image_values: List of raw image column values.
            column: Input column the values come from.

        Returns:
            List of preprocessed image tensors (or None for failed loads).
        """
        return [self._load_single_tensor(v, idx, column) for idx, v in enumerate(image_values)]

    @override
    def compute_features(self, batch: pa.RecordBatch, prev_features: pa.Array = None) -> dict[str, pa.Array]:
        """Extract image embeddings for all samples in the batch.

        1. Images are loaded and transformed.
        2. Model inference is performed in sub-batches defined by `infer.batch_size`.
        3. Results are aggregated into a pyarrow `FixedSizeListArray`.

        Args:
            batch: Raw pyarrow batch.
            prev_features: Pre-computed features (not used).

        Returns:
            Dictionary mapping column-prefixed embedding names to arrays.
        """
        self._ensure_model_loaded()

        available = batch.schema.names
        cols = self.resolve_input(available)
        if not cols:
            logger.warning(f"[{self.name}] no input columns matched in batch")
            return {}

        result: dict[str, pa.Array] = {}
        for col in cols:
            if col not in available:
                logger.warning(f"[ImageEmbeddingProcessor] missing column '{col}'")
                continue

            image_values = batch.column(col).to_pylist()
            image_tensors = self._load_image_tensors(image_values, col)

            self.feature_extractor.eval()
            with torch.no_grad():
                if self.multi_layer:
                    raw = self._compute_features_multi_layer(image_tensors)
                else:
                    raw = self._compute_features_single_layer(image_tensors)

            for k, v in raw.items():
                result[self._output_column_name(col, k)] = v

        self._check_failure_rate()
        return result

    @staticmethod
    def _normalize_embedding(emb: np.ndarray | None, embed_dim: int) -> list[float]:
        """Convert an embedding to a flat list of exactly embed_dim floats."""
        if emb is None:
            return [0.0] * embed_dim
        flat_emb = emb.ravel()
        if flat_emb.size != embed_dim:
            if flat_emb.size > embed_dim:
                flat_emb = flat_emb[:embed_dim]
            else:
                flat_emb = np.pad(flat_emb, (0, embed_dim - flat_emb.size))
        return flat_emb.tolist()

    def _build_fixed_array(self, embeddings: list[np.ndarray | None], embed_dim: int) -> pa.FixedSizeListArray:
        """Build a FixedSizeListArray from a list of embedding vectors.

        Args:
            embeddings: List of embedding arrays or None.
            embed_dim: Expected dimension of each embedding.

        Returns:
            A FixedSizeListArray of float32.
        """
        if embed_dim <= 0:
            raise ValueError(f"embed_dim must be positive, got {embed_dim}")
        flat: list[float] = []
        for emb in embeddings:
            flat.extend(self._normalize_embedding(emb, embed_dim))
        flat_array = pa.array(np.asarray(flat, dtype=np.float32))
        return pa.FixedSizeListArray.from_arrays(flat_array, embed_dim)

    def _compute_features_single_layer(self, image_tensors: list[torch.Tensor | None]) -> dict[str, pa.Array]:
        """Compute embeddings for a single target layer.

        Args:
            image_tensors: List of preprocessed image tensors or None.

        Returns:
            Dictionary with 'embedding' key.
        """
        embeddings: list[np.ndarray | None] = []
        with torch.no_grad():
            for batch_start in range(0, len(image_tensors), self.batch_size):
                batch_slice = image_tensors[batch_start : batch_start + self.batch_size]
                self._process_batch_single(batch_slice, embeddings)

        embed_dim = self._infer_embed_dim(embeddings)
        if embed_dim is None or embed_dim <= 0:
            return {}
        return {"embedding": self._build_fixed_array(embeddings, embed_dim)}

    def _process_batch_single(
        self, batch_slice: list[torch.Tensor | None], embeddings: list[np.ndarray | None]
    ) -> None:
        """Process a single batch for single-layer embedding extraction.

        Args:
            batch_slice: Subset of image tensors.
            embeddings: Output list to append embeddings to.
        """
        valid = [t for t in batch_slice if t is not None]
        if not valid:
            embeddings.extend([None] * len(batch_slice))
            return

        batch_tensor = torch.stack(valid).to(self.device)
        out = self.feature_extractor(batch_tensor)
        if isinstance(out, dict):
            flat_feats = [layer_output.flatten(1) for layer_output in out.values()]
            feats = torch.cat(flat_feats, dim=1)
        else:
            feats = out.flatten(1) if out.dim() > 2 else out
        batch_embeddings_np = feats.detach().cpu().numpy().astype("float32")

        pos = 0
        for item_or_none in batch_slice:
            if item_or_none is None:
                embeddings.append(None)
            else:
                embeddings.append(batch_embeddings_np[pos])
                pos += 1

    def _infer_embed_dim(self, embeddings: list[np.ndarray | None]) -> int | None:
        """Infer embedding dimension from the first valid embedding.

        Args:
            embeddings: List of embeddings or None.

        Returns:
            Embedding dimension, or None if no valid embeddings exist.
        """
        if self._embed_dim is not None:
            return self._embed_dim
        for emb in embeddings:
            if emb is not None:
                self._embed_dim = int(emb.size)
                return self._embed_dim
        return None

    def _compute_features_multi_layer(self, image_tensors: list[torch.Tensor | None]) -> dict[str, pa.Array]:
        """Compute embeddings for multiple target layers.

        Each layer's output is flattened and stored in a separate column
        named ``emb_<layer_name>`` (with dots replaced by underscores).

        Args:
            image_tensors: List of preprocessed image tensors or None.

        Returns:
            Dictionary mapping layer column names to FixedSizeListArrays.
        """
        layer_cols = [f"emb_{layer.replace('.', '_')}" for layer in self.target_layers]
        channel_cols = [f"{col}_channels" for col in layer_cols]
        per_layer_embeddings: dict[str, list[np.ndarray | None]] = {col: [] for col in layer_cols}
        per_layer_channels: dict[str, list[int | None]] = {col: [] for col in channel_cols}

        with torch.no_grad():
            for batch_start in range(0, len(image_tensors), self.batch_size):
                batch_slice = image_tensors[batch_start : batch_start + self.batch_size]
                self._process_batch_multi(
                    batch_slice, layer_cols, channel_cols, per_layer_embeddings, per_layer_channels
                )

        return self._build_multi_layer_results(layer_cols, channel_cols, per_layer_embeddings, per_layer_channels)

    def _build_batch_np_dict(
        self,
        out_dict: dict[str, torch.Tensor],
        valid_len: int,
    ) -> dict[str, np.ndarray]:
        """Build per-layer numpy arrays from a batch of forward pass outputs.

        Args:
            out_dict: Output dict from the feature extractor.
            valid_len: Number of valid (non-None) samples in the batch.

        Returns:
            Dict mapping layer/column names to numpy arrays.
        """
        batch_np_dict: dict[str, np.ndarray] = {}
        for layer_name in self.target_layers:
            col = f"emb_{layer_name.replace('.', '_')}"
            feats = out_dict[layer_name]
            flat_feats = feats.flatten(1) if feats.dim() > 2 else feats
            batch_np_dict[col] = flat_feats.detach().cpu().numpy().astype("float32")
            batch_np_dict[f"{col}_channels"] = np.full(valid_len, feats.shape[1], dtype=np.int32)
        return batch_np_dict

    @staticmethod
    def _append_none_row(
        layer_cols: list[str],
        channel_cols: list[str],
        per_layer_embeddings: dict[str, list[np.ndarray | None]],
        per_layer_channels: dict[str, list[int | None]],
    ) -> None:
        """Append None entries for all layer/channel columns."""
        for col in layer_cols:
            per_layer_embeddings[col].append(None)
        for col in channel_cols:
            per_layer_channels[col].append(None)

    @staticmethod
    def _append_valid_row(
        pos: int,
        layer_cols: list[str],
        channel_cols: list[str],
        batch_np_dict: dict[str, np.ndarray],
        per_layer_embeddings: dict[str, list[np.ndarray | None]],
        per_layer_channels: dict[str, list[int | None]],
    ) -> None:
        """Append embeddings for a valid (non-None) item at the given position."""
        for col in layer_cols:
            per_layer_embeddings[col].append(batch_np_dict[col][pos])
        for col in channel_cols:
            per_layer_channels[col].append(int(batch_np_dict[col][pos]))

    @staticmethod
    def _append_batch_results(
        batch_slice: list[torch.Tensor | None],
        layer_cols: list[str],
        channel_cols: list[str],
        batch_np_dict: dict[str, np.ndarray],
        per_layer_embeddings: dict[str, list[np.ndarray | None]],
        per_layer_channels: dict[str, list[int | None]],
    ) -> None:
        """Append per-layer results for a batch to the per-layer collections.

        Args:
            batch_slice: Subset of image tensors.
            layer_cols: Layer column names.
            channel_cols: Channel column names.
            batch_np_dict: Numpy arrays per column.
            per_layer_embeddings: Per-layer embedding lists to append to.
            per_layer_channels: Per-layer channel lists to append to.
        """
        pos = 0
        for item_or_none in batch_slice:
            if item_or_none is None:
                ImageEmbeddingProcessor._append_none_row(
                    layer_cols, channel_cols, per_layer_embeddings, per_layer_channels
                )
            else:
                ImageEmbeddingProcessor._append_valid_row(
                    pos, layer_cols, channel_cols, batch_np_dict, per_layer_embeddings, per_layer_channels
                )
                pos += 1

    def _process_batch_multi(
        self,
        batch_slice: list[torch.Tensor | None],
        layer_cols: list[str],
        channel_cols: list[str],
        per_layer_embeddings: dict[str, list[np.ndarray | None]],
        per_layer_channels: dict[str, list[int | None]],
    ) -> None:
        """Process a single batch for multi-layer embedding extraction.

        Args:
            batch_slice: Subset of image tensors.
            layer_cols: Layer column names.
            channel_cols: Channel column names.
            per_layer_embeddings: Per-layer embedding lists to append to.
            per_layer_channels: Per-layer channel lists to append to.
        """
        valid = [t for t in batch_slice if t is not None]
        if not valid:
            for col in layer_cols:
                per_layer_embeddings[col].extend([None] * len(batch_slice))
            for col in channel_cols:
                per_layer_channels[col].extend([None] * len(batch_slice))
            return

        batch_tensor = torch.stack(valid).to(self.device)
        out_dict = self.feature_extractor(batch_tensor)
        batch_np_dict = self._build_batch_np_dict(out_dict, len(valid))
        ImageEmbeddingProcessor._append_batch_results(
            batch_slice, layer_cols, channel_cols, batch_np_dict, per_layer_embeddings, per_layer_channels
        )

    @staticmethod
    def _find_embed_dim(embeddings: list[np.ndarray | None]) -> int | None:
        """Find the embedding dimension from the first non-None embedding."""
        for emb in embeddings:
            if emb is not None:
                return int(emb.size)
        return None

    def _build_multi_layer_results(
        self,
        layer_cols: list[str],
        channel_cols: list[str],
        per_layer_embeddings: dict[str, list[np.ndarray | None]],
        per_layer_channels: dict[str, list[int | None]],
    ) -> dict[str, pa.Array]:
        """Build the result dictionary from per-layer collections.

        Args:
            layer_cols: Layer column names.
            channel_cols: Channel column names.
            per_layer_embeddings: Per-layer embedding lists.
            per_layer_channels: Per-layer channel lists.

        Returns:
            Dictionary mapping column names to Arrow arrays.
        """
        result: dict[str, pa.Array] = {}
        for col in layer_cols:
            embeddings = per_layer_embeddings[col]
            embed_dim = self._find_embed_dim(embeddings)
            if embed_dim is None or embed_dim == 0:
                continue
            result[col] = self._build_fixed_array(embeddings, embed_dim)
        for col in channel_cols:
            vals = [v if v is not None else 0 for v in per_layer_channels[col]]
            if any(v is not None for v in per_layer_channels[col]):
                result[col] = pa.array(vals, type=pa.int32())
        return result

    # utils functions
    def _load_model(self, arch: str, device: str) -> Any:
        """Load a pre-trained torchvision model.

        Args:
            arch: Model architecture name (e.g., 'resnet18', 'resnet50').
            device: Device to load the model on ('cpu' or 'cuda').

        Returns:
            The loaded PyTorch model.
        """
        try:
            model = torchvision.models.get_model(arch, weights="DEFAULT")
        except Exception:
            # Fallback for older torchvision that lacks get_model()
            model = getattr(torchvision.models, arch)(pretrained=True)
        return model.to(device)

    def _make_extractor(self, model: torch.nn.Module, target_layer: Any) -> Any:
        """Create a feature extractor from a model.

        Args:
            model: The PyTorch model to extract features from.
            target_layer: Layer name (str), index (int), or list of names to extract.

        Returns:
            A feature extractor that returns the requested layer outputs.
        """
        names = list(dict(model.named_modules()).keys())
        if isinstance(target_layer, list):
            nodes = {n: n for n in target_layer}
        elif isinstance(target_layer, int):
            idx = target_layer if target_layer >= 0 else len(names) + target_layer
            layer_name = names[idx]
            nodes = {layer_name: "features"}
        else:
            nodes = {target_layer: "features"}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return create_feature_extractor(model, return_nodes=nodes)
