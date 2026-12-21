"""Domain gap processor for measuring distribution distance between datasets.

This module contains the DomainGapProcessor class that computes statistical
distances (KL divergence, MMD variants, FID, Wasserstein, PAD, CMD) between
source and target datasets using embeddings — numerical vectors produced by
a features processor (e.g. ``features_embeddings``) or read from the data.
"""

from __future__ import annotations

import logging
from math import comb
import os
from pathlib import Path
import tempfile
from typing import Any, Final

from dqm_ml_core import GapProcessor
from dqm_ml_core.models.processors import DomainGapProcessorConfig
from dqm_ml_core.utils.histogram import clipped_histogram
from dqm_ml_core.utils.matching import has_pattern
from dqm_ml_core.utils.vectors import to_float64_matrix
import numpy as np
import pyarrow as pa
import torch

# COMPATIBILITY : from typing import Any, override # When support of 3.11 will be removed
from typing_extensions import override

_MISSING_EMB_MSG = "missing __emb__ — set summary.store_embeddings=true"

# Features processors that produce embedding columns today.  The embedding
# contract error names them so a misconfigured input points at a fix;
# extend this tuple when new encoders land.
_EMBEDDING_PRODUCERS: Final[tuple[str, ...]] = ("features_embeddings",)

logger = logging.getLogger(__name__)


def _debug_enabled() -> bool:
    """Check whether debug data generation is enabled via environment variable.

    Returns:
        True if ``DQM_ML_DEBUG`` is set to a truthy value ("1", "true", "yes").
    """
    return os.environ.get("DQM_ML_DEBUG", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }


# CMD squashes embeddings through a sigmoid before computing moments.  Values
# with |x| above this bound land within 0.01 of the 0/1 plateaus
# (sigmoid(4.6) ~= 0.990), where the moments carry almost no information.
_CMD_SATURATION_ABS: Final[float] = 4.6
# Share of saturated values above which the cmd saturation warning fires.
_CMD_SATURATION_SHARE: Final[float] = 0.5
# Share of histogrammed values outside summary.histogram.range above which
# the wasserstein_1d range warning fires.
OUT_OF_RANGE_WARNING: Final[float] = 0.01


def _sum_fixed(
    fixed_list_array: pa.FixedSizeListArray,
) -> tuple[np.ndarray, int]:
    """Sum all FixedSizeList entries into a single numpy vector.

    Args:
        fixed_list_array: Input FixedSizeListArray.

    Returns:
        Tuple of (sum_vector, list_size).
    """
    vals = np.asarray(fixed_list_array.values.to_numpy(), dtype=np.float64)
    list_size = len(fixed_list_array[0])
    return vals.reshape(-1, list_size).sum(axis=0), list_size


def _sum_scalar(arr: pa.Array) -> int:
    """Sum all values in a pyarrow Array and return as int.

    Args:
        arr: Input pyarrow Array.

    Returns:
        Integer sum of all elements.
    """
    return int(np.asarray(arr.to_numpy()).sum())


def _outside_share(stats: dict[str, pa.Array], counts: np.ndarray) -> float:
    """Share of the histogrammed values that fell outside the range and were clipped.

    Args:
        stats: Aggregated statistics of one side, with ``__hist_outside__``.
        counts: Its histogram counts, every histogrammed value included.

    Returns:
        The share, or NaN when the statistics do not hold the count.
    """
    total = int(counts.sum())
    if "__hist_outside__" not in stats or total == 0:
        return float("nan")
    return _sum_scalar(stats["__hist_outside__"]) / total


def _mmd_rbf(src_emb: np.ndarray, tgt_emb: np.ndarray, gamma: float) -> float:
    """Compute Maximum Mean Discrepancy with an RBF kernel.

    Uses the biased estimator matching the legacy implementation:
        MMD^2 = mean(K_xx) + mean(K_yy) - 2 * mean(K_xy)

    The RBF kernel uses non-squared Euclidean distance (matching legacy):
        K(x, y) = exp(-gamma * ||x - y||)

    Args:
        src_emb: Source embeddings, shape (N, D).
        tgt_emb: Target embeddings, shape (M, D).
        gamma: RBF kernel coefficient.

    Returns:
        Scalar MMD^2 value.
    """
    m, n = len(src_emb), len(tgt_emb)
    if m <= 1 or n <= 1:
        return 0.0

    # pairwise Euclidean distances (non-squared, matching legacy torch.cdist)
    sq_src = np.sum(src_emb**2, axis=1, keepdims=True)
    sq_tgt = np.sum(tgt_emb**2, axis=1, keepdims=True)
    cross = src_emb @ tgt_emb.T
    dist_xy = np.sqrt(np.maximum(0.0, sq_src - 2 * cross + sq_tgt.T))

    k_xy = np.exp(-gamma * dist_xy)

    # Within-source
    sq_src_src = np.sum(src_emb**2, axis=1, keepdims=True)
    cross_xx = src_emb @ src_emb.T
    dist_xx = np.sqrt(np.maximum(0.0, sq_src_src - 2 * cross_xx + sq_src_src.T))
    k_xx = np.exp(-gamma * dist_xx)

    # Within-target
    sq_tgt_tgt = np.sum(tgt_emb**2, axis=1, keepdims=True)
    cross_yy = tgt_emb @ tgt_emb.T
    dist_yy = np.sqrt(np.maximum(0.0, sq_tgt_tgt - 2 * cross_yy + sq_tgt_tgt.T))
    k_yy = np.exp(-gamma * dist_yy)

    mmd2 = k_xx.mean() + k_yy.mean() - 2 * k_xy.mean()
    return float(max(mmd2, 0.0))


def _mmd_poly(
    src_emb: np.ndarray,
    tgt_emb: np.ndarray,
    degree: float,
    gamma: float,
    coefficient0: float,
) -> float:
    """Compute Maximum Mean Discrepancy with a polynomial kernel.

    Uses the biased estimator matching the legacy implementation:
        MMD^2 = mean(K_xx) + mean(K_yy) - 2 * mean(K_xy)

    Polynomial kernel: K(a, b) = (gamma * <a, b> + coefficient0)^degree

    Args:
        src_emb: Source embeddings, shape (N, D).
        tgt_emb: Target embeddings, shape (M, D).
        degree: Polynomial degree.
        gamma: Scaling factor for the dot product.
        coefficient0: Bias term.

    Returns:
        Scalar MMD^2 value.
    """
    m, n = len(src_emb), len(tgt_emb)
    if m <= 1 or n <= 1:
        return 0.0

    def _poly_kernel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return (gamma * (a @ b.T) + coefficient0) ** degree  # type: ignore[no-any-return]

    k_xx = _poly_kernel(src_emb, src_emb)
    k_yy = _poly_kernel(tgt_emb, tgt_emb)
    k_xy = _poly_kernel(src_emb, tgt_emb)

    mmd2 = k_xx.mean() + k_yy.mean() - 2 * k_xy.mean()
    return float(max(mmd2, 0.0))


def _pad_distance(src_emb: np.ndarray, tgt_emb: np.ndarray, evaluator: str, seed: int = 42) -> float:
    """Compute Proxy A-Distance (PAD) using a linear SVM.

    Trains an SVM to discriminate source vs target, then returns
    2 * (1 - 2 * error) where error is MSE or MAE of the classifier.

    Args:
        src_emb: Source embeddings, shape (N, D).
        tgt_emb: Target embeddings, shape (M, D).
        evaluator: Error metric, "mse" or "mae".
        seed: Seed of the classifier (``compute.seed``).

    Returns:
        PAD scalar value.

    Raises:
        ImportError: If scikit-learn is not installed.
    """
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.svm import SVC

    x_svm = np.vstack([src_emb, tgt_emb])
    y = np.hstack([np.zeros(len(src_emb)), np.ones(len(tgt_emb))])

    svm = CalibratedClassifierCV(
        SVC(C=1, kernel="linear", random_state=seed, verbose=0, gamma="auto"),
        ensemble=False,
    )
    svm.fit(x_svm, y)
    pred = svm.predict_proba(x_svm)

    y_onehot = np.zeros_like(pred)
    y_onehot[np.arange(len(y)), y.astype(int)] = 1

    error = float(np.mean((pred - y_onehot) ** 2)) if evaluator == "mse" else float(np.mean(np.abs(pred - y_onehot)))

    return 2.0 * (1.0 - 2.0 * error)


class DomainGapProcessor(GapProcessor):
    """Computes statistical distances between source and target dataselections using embeddings.

    Inputs are embeddings — one numerical vector per sample, produced by a
    features processor (e.g. ``features_embeddings``) or read from the data.
    The contract is validated at the first batch: a missing column, a
    scalar, a string, or a variable-length list fails with a guidance
    error naming the producers instead of silently skipping.

    This processor works in two stages:
    1. Dataset Summary: Aggregates high-dimensional embeddings into
        compact statistics (mean, variance, outer products, histograms).
    2. Delta Computation: Uses these summaries to calculate distance
        metrics between a source and a target dataset.

    Supported Delta Metrics:
      - ``klmvn_diag``: KL divergence assuming a multivariate Normal
        distribution with a diagonal covariance matrix.
      - ``mmd_linear``: Maximum Mean Discrepancy with a linear kernel.
      - ``mmd_rbf``: Maximum Mean Discrepancy with an RBF kernel.
      - ``mmd_poly``: Maximum Mean Discrepancy with a polynomial kernel.
      - ``fid``: Frechet Inception Distance.
      - ``wasserstein_1d``: Average 1D Wasserstein distance across
        embedding dimensions, approximated via histograms.
      - ``pad``: Proxy A-Distance via linear SVM.
      - ``cmd``: Central Moment Discrepancy — per-dimension central
        moments up to order k, compared with a Euclidean distance per
        order; works on any embedding, one or several columns.
    """

    def __init__(
        self,
        name: str = "domain_gap",
        config: dict[str, Any] | None = None,
    ):
        """Initialize the domain gap processor.

        Args:
            name: Unique name of the processor instance.
            config: Configuration dictionary containing:
                - input:
                    - embedding_col: Column name containing embeddings (default: "embedding").
                    - embedding_cols: List of column names for multi-layer metrics (CMD).
                - summary:
                    - collect_sum_outer: Whether to compute outer products (needed for FID).
                    - collect_hist_1d: Whether to compute histograms (needed for Wasserstein).
                    - hist_dims: Number of dimensions to histogram.
                    - hist_bins: Number of bins per histogram.
                    - store_embeddings: Whether to store raw embeddings for full-data metrics.
                - delta:
                    - metric: Target metric name.
                    - k: Number of moments (CMD only, default 5).
                    - feature_weights: Per-layer weights (CMD only).
                    - kernel_params: Kernel parameters (MMD-RBF/Poly).
                - method:
                    - evaluator: Error metric for PAD ("mse" or "mae").
        """
        super().__init__(name, config)

        cfg = DomainGapProcessorConfig.model_validate({**self.config, "name": self.name})
        self._validate_and_set_columns(cfg)
        self.delta_metric = cfg.distance.metric.lower()
        self.is_cmd = self.delta_metric == "cmd"
        self._configure_summary(cfg)
        self._configure_cmd(cfg)
        self._configure_kernel_and_pad(cfg)

    def _validate_and_set_columns(self, cfg: DomainGapProcessorConfig) -> None:
        """Validate and set embedding column configuration."""
        if not cfg.columns.input:
            raise ValueError("columns.input is required for domain_gap processor")
        self.embedding_col = cfg.columns.input[0]
        self.embedding_cols = list(cfg.columns.input)
        self._columns_resolved = not (any(has_pattern(c) for c in cfg.columns.input) or cfg.columns.exclude)

    def _resolve_summary_bool(self, cfg: DomainGapProcessorConfig, attr: str, default: bool) -> bool:
        """Resolve a summary boolean config value with a fallback default."""
        if cfg.summary and getattr(cfg.summary, attr, None) is not None:
            return bool(getattr(cfg.summary, attr))
        return default

    def _configure_summary(self, cfg: DomainGapProcessorConfig) -> None:
        """Configure summary collection flags and histogram parameters.

        The default histogram range (-3, 3) targets roughly normalized
        embeddings; embeddings on another scale should set
        ``summary.histogram.range`` — out-of-range values are clipped by
        the wasserstein_1d histograms into their edge bins, and a warning
        fires once when more than 1 % of the values fall outside.
        """
        full_data_metrics = {"mmd_rbf", "mmd_poly", "pad"}
        auto_store_emb = self.delta_metric in full_data_metrics
        auto_sum_outer = self.delta_metric == "fid"

        self.collect_sum_outer = self._resolve_summary_bool(cfg, "collect_sum_outer", auto_sum_outer)
        self.store_embeddings = self._resolve_summary_bool(cfg, "store_embeddings", auto_store_emb)

        self.hist_dims = 64
        self.hist_bins = 32
        self.hist_range = (-3.0, 3.0)
        self._hist_dims_explicit = False
        self._hist_dims_warned = False
        if cfg.summary and cfg.summary.histogram:
            self._hist_dims_explicit = "dims" in cfg.summary.histogram.model_fields_set
            self.collect_hist_1d = True
            self.hist_dims = cfg.summary.histogram.dims
            self.hist_bins = cfg.summary.histogram.bins
            self.hist_range = (
                float(cfg.summary.histogram.range[0]),
                float(cfg.summary.histogram.range[1]),
            )
        else:
            self.collect_hist_1d = self.delta_metric == "wasserstein_1d"
        self._hist_range_warned = False

    def _configure_cmd(self, cfg: DomainGapProcessorConfig) -> None:
        """Configure CMD-specific parameters."""
        self._cmd_saturation_warned = False
        if not self.is_cmd:
            if cfg.distance.feature_weights is not None:
                logger.warning(
                    f"[{self.name}] distance.feature_weights is set but only the "
                    f"'cmd' metric uses it; it has no effect on metric '{self.delta_metric}'."
                )
            return
        self.cmd_k = cfg.distance.k or 5
        self.cmd_embedding_cols = cfg.columns.input if cfg.columns and cfg.columns.input else [self.embedding_col]
        self.cmd_feature_weights = list(cfg.distance.feature_weights or [1.0] * len(self.cmd_embedding_cols))

    def _configure_kernel_and_pad(self, cfg: DomainGapProcessorConfig) -> None:
        """Configure kernel parameters and PAD evaluator."""
        self.kernel_params = dict(cfg.distance.kernel_params) if cfg.distance.kernel_params else {}
        self.pad_evaluator = cfg.distance.evaluator or "mse"
        self.epsilon = cfg.distance.epsilon
        self.klmvn_var_eps = cfg.distance.klmvn_var_eps

    def check_config(self) -> None:
        """Validate configuration.

        Kept for backward compatibility. All config is already
        parsed in ``__init__``.
        """

    def _embedding_cols(self) -> list[str]:
        """Get the embedding columns based on metric type.

        For CMD, returns all configured embedding columns.
        For other metrics, returns the single primary embedding column.

        Returns:
            List of embedding column names.
        """
        if self.is_cmd:
            return self.cmd_embedding_cols
        return [self.embedding_col]

    @override
    def needed_columns(self) -> list[str]:
        """Return the list of columns required for domain gap computation.

        Returns:
            List of embedding column names needed for the configured metric.
        """
        return self._embedding_cols()

    # utils functions
    @staticmethod
    def _resolve_device(device: str) -> str:
        """Resolve ``"auto"`` to CUDA if available, else CPU."""
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device

    def _resolve_embedding_patterns(self, available: list[str]) -> None:
        """Resolve ``columns.input`` (patterns, then ``exclude``) on the first batch.

        Updates ``embedding_col`` and ``embedding_cols`` / ``cmd_embedding_cols`` in place;
        ``cmd`` keeps the weight of each column written by name.

        Raises:
            ValueError: If a metric other than ``cmd`` is left with another
                number of columns than one.
        """
        if self._columns_resolved:
            return
        matched = self.resolve_input(available)
        if self.is_cmd:
            weights = dict(zip(self.cmd_embedding_cols, self.cmd_feature_weights, strict=True))
            self.cmd_embedding_cols = matched
            self.cmd_feature_weights = [weights.get(c, 1.0) for c in matched]
        elif len(matched) != 1:
            raise ValueError(
                f"[{self.name}] domain_gap '{self.delta_metric}' compares one embedding column; "
                f"columns.input resolved to {matched}"
            )
        if matched:
            self.embedding_col = matched[0]
        self.embedding_cols = matched
        self._columns_resolved = True

    def _require_embedding(self, col: str, features: dict[str, pa.Array]) -> pa.FixedSizeListArray:
        """Return the column as a fixed-size numeric-list array, or raise.

        Args:
            col: Embedding column name (after pattern resolution).
            features: Feature arrays from the batch.

        Returns:
            The column as a ``FixedSizeListArray`` whose value type is
            floating or integer.

        Raises:
            ValueError: If the column is missing or is not an embedding
                (embeddings: one numerical vector per sample).
        """
        available = list(features)
        arr = features.get(col)
        if arr is None:
            raise self._embedding_contract_error(
                col, "the column is not present among the computed features", available
            )
        if isinstance(arr, pa.ChunkedArray):
            combined = arr.combine_chunks()
            arr = combined.chunk(0) if isinstance(combined, pa.ChunkedArray) else combined
        if not isinstance(arr, pa.FixedSizeListArray):
            raise self._embedding_contract_error(col, f"Arrow type {arr.type} (not a fixed-size list)", available)
        value_type = arr.type.value_type
        if not (pa.types.is_floating(value_type) or pa.types.is_integer(value_type)):
            raise self._embedding_contract_error(col, f"Arrow type {arr.type} (non-numeric elements)", available)
        return arr

    def _embedding_contract_error(self, col: str, found: str, available: list[str]) -> ValueError:
        """Build the guidance error for a non-embedding gap input.

        Args:
            col: Embedding column name.
            found: Description of what was actually found.
            available: Feature columns available in the batch.

        Returns:
            The error to raise, naming the contract and the features
            processors that produce embeddings.
        """
        producers = " or ".join(f"'type: {p}'" for p in _EMBEDDING_PRODUCERS)
        return ValueError(
            f"[{self.name}] column '{col}' is not an embedding: found {found}. "
            f"Domain gap metrics consume embeddings — one numerical vector per "
            f"sample (a fixed-size list of a numeric type) produced by a features "
            f"processor; chain {producers} before the domain_gap processor. "
            f"Available feature columns: {available}."
        )

    def _warn_if_dims_above_width(self, embed_dim: int) -> None:
        """Warn once when ``summary.histogram.dims`` is set above the embedding width.

        The default ``dims`` stays silent: it means the first 64 dimensions,
        or all of them if fewer.
        """
        if self._hist_dims_warned or not self._hist_dims_explicit or self.hist_dims <= embed_dim:
            return
        logger.warning(
            f"[{self.name}] summary.histogram.dims is {self.hist_dims} but '{self.embedding_col}' "
            f"is {embed_dim} wide: wasserstein_1d uses its {embed_dim} dimensions"
        )
        self._hist_dims_warned = True

    def _warn_if_out_of_range(self, emb_matrix: np.ndarray, use_dims: int) -> None:
        """Warn once when more than 1 % of the histogrammed values fall outside the range.

        Args:
            emb_matrix: Batch embeddings (n, embed_dim).
            use_dims: Number of leading dimensions being histogrammed.
        """
        if self._hist_range_warned:
            return
        low, high = self.hist_range
        tracked = emb_matrix[:, :use_dims]
        total = tracked.size
        if total == 0:
            return
        share = np.count_nonzero((tracked < low) | (tracked > high)) / total
        if share <= OUT_OF_RANGE_WARNING:
            return
        logger.warning(
            f"[{self.name}] {share:.1%} of histogrammed embedding values fall outside "
            f"the configured range {self.hist_range} and are clipped into the edge bins, "
            f"so wasserstein_1d under-reads the gap; the default targets roughly "
            f"normalized embeddings. Set summary.histogram.range to your embeddings' "
            f"scale, or normalize them upstream, so wasserstein_1d remains meaningful."
        )
        self._hist_range_warned = True

    @override
    def compute_batch_metric(self, features: dict[str, pa.Array]) -> dict[str, pa.Array]:
        """Reduce a batch of embeddings into summary statistics.

        For single-column metrics, computes ``count``, ``__sum__``,
        ``__sum_sq__``, and optionally ``__sum_outer__``,
        ``__hist_counts__`` with ``__hist_outside__`` (the values clipped
        into the edge bins) and the raw embeddings (``__emb__``). The
        working totals use ``__x__`` names so the metrics writer never
        outputs them; ``count`` stays visible.

        For CMD, computes raw moments up to order k for each embedding
        column.

        Args:
            features: Dictionary of feature arrays from the batch.

        Returns:
            Dictionary of aggregated statistics per batch.

        Raises:
            ValueError: If the embedding column is missing or is not an
                embedding (a fixed-size list of a numeric type), with
                guidance naming the features processors that produce
                embeddings.
        """
        self._resolve_embedding_patterns(list(features.keys()))
        if self.is_cmd:
            return self._compute_batch_metric_cmd(features)

        emb = self._require_embedding(self.embedding_col, features)

        # Convert to float64 before any sum: accumulating in float32 loses the
        # variance of offset data (__sum_sq__ / n - mean^2 cancels to rounding).
        emb_matrix = to_float64_matrix(emb, self.embedding_col)
        num_samples, embed_dim = emb_matrix.shape

        out: dict[str, pa.Array] = {}
        out["count"] = pa.array([num_samples], type=pa.int64())
        sum_vec = emb_matrix.sum(axis=0)
        out["__sum__"] = pa.FixedSizeListArray.from_arrays(pa.array(sum_vec), embed_dim)
        sum_sq_vec = (emb_matrix * emb_matrix).sum(axis=0)
        out["__sum_sq__"] = pa.FixedSizeListArray.from_arrays(pa.array(sum_sq_vec), embed_dim)

        # optional: __sum_outer__ for FID
        if self.collect_sum_outer:
            sum_outer_product = (emb_matrix.T @ emb_matrix).reshape(-1)
            outer_dim = embed_dim * embed_dim
            out["__sum_outer__"] = pa.FixedSizeListArray.from_arrays(pa.array(sum_outer_product), outer_dim)

        # optional: histograms for Wasserstein-1D
        if self.collect_hist_1d:
            use_dims = min(embed_dim, self.hist_dims)
            self._warn_if_dims_above_width(embed_dim)
            self._warn_if_out_of_range(emb_matrix, use_dims)
            low, high = self.hist_range
            edges = np.linspace(low, high, self.hist_bins + 1)
            hist_list: list[np.ndarray] = []
            outside = 0
            for j in range(use_dims):
                hist_1d = clipped_histogram(emb_matrix[:, j], edges)
                hist_list.append(hist_1d.counts)
                outside += hist_1d.underflow + hist_1d.overflow
            hist_all = np.stack(hist_list, axis=0).reshape(-1)
            out["__hist_counts__"] = pa.FixedSizeListArray.from_arrays(pa.array(hist_all), self.hist_bins * use_dims)
            out["__hist_outside__"] = pa.array([outside], type=pa.int64())

        # optional: raw embeddings for full-data metrics (MMD-RBF, MMD-Poly, PAD)
        if self.store_embeddings:
            out["__emb__"] = emb

        return out

    def _compute_batch_metric_cmd(self, features: dict[str, pa.Array]) -> dict[str, pa.Array]:
        """Compute per-batch raw moment power sums for CMD, per dimension.

        Follows the per-coordinate definition of Central Moment
        Discrepancy (Zellinger et al., ICLR 2017): each embedding
        dimension is one coordinate with one value per sample.  For each
        CMD column, applies a sigmoid (bounding the support to [0, 1])
        and accumulates ``sum(x^j)`` over the samples, for j=1..k, giving
        one length-D vector per order.  These are aggregated across
        batches in ``_compute_cmd_aggregate`` and converted to central
        moments in ``_compute_delta_cmd``.  Any fixed-size numeric vector
        is accepted; no channel or spatial structure is read.

        Args:
            features: Dictionary of feature arrays from the batch.

        Returns:
            Dictionary of power sums and counts per batch.

        Raises:
            ValueError: If a CMD column is missing or is not an embedding
                (a fixed-size list of a numeric type).
        """
        out: dict[str, pa.Array] = {}
        for col in self.cmd_embedding_cols:
            emb = self._require_embedding(col, features)
            mat = to_float64_matrix(emb, col)
            batch_n = len(mat)
            if batch_n == 0:
                continue

            self._warn_if_cmd_saturated(col, mat)
            # Sigmoid squash: bounds the support to [0, 1], as CMD requires.
            mat = 1.0 / (1.0 + np.exp(-mat))

            out[f"cmd_{col}_n"] = pa.array([batch_n], type=pa.int64())

            # Raw moment sums per dimension: sum over samples of x^j, j=1..k
            for j in range(1, self.cmd_k + 1):
                power_sum = np.power(mat, j).sum(axis=0)
                out[f"__cmd_{col}_sum_{j}__"] = pa.FixedSizeListArray.from_arrays(pa.array(power_sum), len(power_sum))

        return out

    def _warn_if_cmd_saturated(self, col: str, emb_matrix: np.ndarray) -> None:
        """Warn once when most values sit on the CMD sigmoid plateaus.

        Args:
            col: Embedding column name.
            emb_matrix: Batch embeddings (n, embed_dim), before the sigmoid.
        """
        if self._cmd_saturation_warned or emb_matrix.size == 0:
            return
        share = np.count_nonzero(np.abs(emb_matrix) > _CMD_SATURATION_ABS) / emb_matrix.size
        if share <= _CMD_SATURATION_SHARE:
            return
        logger.warning(
            f"[{self.name}] {share:.0%} of the values of embedding column '{col}' "
            f"have |x| > {_CMD_SATURATION_ABS}: cmd's sigmoid squashes them onto its "
            f"0/1 plateaus, where the moments carry almost no information. Normalize "
            f"the embeddings upstream so cmd remains meaningful."
        )
        self._cmd_saturation_warned = True

    @override
    def compute(self, batch_metrics: dict[str, pa.Array]) -> dict[str, pa.Array]:
        """Aggregate batch-level summary statistics into global dataselection statistics.

        For summary-based metrics, aggregates ``count``, ``__sum__``, ``__sum_sq__``, etc.
        For CMD, aggregates per-batch power sums for later central moment
        computation in compute_delta.
        For store_embeddings, concatenates raw embedding arrays.

        Args:
            batch_metrics: Dictionary containing batch-level statistics.

        Returns:
            Dictionary containing aggregated dataset-level statistics.
        """
        if not batch_metrics:
            return {}

        if self.is_cmd:
            return self._compute_cmd_aggregate(batch_metrics)

        out: dict[str, pa.Array] = {}

        # count
        if "count" not in batch_metrics:
            return {}
        total_n = _sum_scalar(batch_metrics["count"])
        out["count"] = pa.array([total_n], type=pa.int64())

        # __sum__ / __sum_sq__
        if "__sum__" in batch_metrics:
            sum_vec, list_size = _sum_fixed(batch_metrics["__sum__"])
            out["__sum__"] = pa.FixedSizeListArray.from_arrays(pa.array(sum_vec), list_size)
        if "__sum_sq__" in batch_metrics:
            sum_sq_vec, list_size2 = _sum_fixed(batch_metrics["__sum_sq__"])
            out["__sum_sq__"] = pa.FixedSizeListArray.from_arrays(pa.array(sum_sq_vec), list_size2)

        # optional __sum_outer__
        if "__sum_outer__" in batch_metrics:
            so_vals = np.asarray(batch_metrics["__sum_outer__"].values.to_numpy(), dtype=np.float64)
            outer_dim = len(batch_metrics["__sum_outer__"][0])
            out["__sum_outer__"] = pa.FixedSizeListArray.from_arrays(
                pa.array(so_vals.reshape(-1, outer_dim).sum(axis=0)), outer_dim
            )

        # optional __hist_counts__
        if "__hist_counts__" in batch_metrics:
            h_vals = np.asarray(batch_metrics["__hist_counts__"].values.to_numpy(), dtype=np.int64)
            h_len = len(batch_metrics["__hist_counts__"][0])
            out["__hist_counts__"] = pa.FixedSizeListArray.from_arrays(
                pa.array(h_vals.reshape(-1, h_len).sum(axis=0)), h_len
            )

        if "__hist_outside__" in batch_metrics:
            out["__hist_outside__"] = pa.array([_sum_scalar(batch_metrics["__hist_outside__"])], type=pa.int64())

        # raw embeddings for full-data metrics: kept in their input type
        # (float32 stays float32); delta converts them to float64.
        if self.store_embeddings and "__emb__" in batch_metrics:
            emb = batch_metrics["__emb__"]
            if isinstance(emb, pa.ChunkedArray):
                emb = emb.combine_chunks()
            out["__emb__"] = emb

        return out

    def _compute_cmd_aggregate(self, batch_metrics: dict[str, pa.Array]) -> dict[str, pa.Array]:
        """Aggregate CMD power sums across batches.

        Args:
            batch_metrics: Dictionary containing per-batch power sums.

        Returns:
            Dictionary with aggregated power sums and total count per layer.
        """
        out: dict[str, pa.Array] = {}
        for col in self.cmd_embedding_cols:
            n_key = f"cmd_{col}_n"
            if n_key not in batch_metrics:
                continue

            total_n = _sum_scalar(batch_metrics[n_key])
            if total_n == 0:
                continue
            out[n_key] = pa.array([total_n], type=pa.int64())

            for j in range(1, self.cmd_k + 1):
                sum_key = f"__cmd_{col}_sum_{j}__"
                if sum_key in batch_metrics:
                    sum_vec, dim = _sum_fixed(batch_metrics[sum_key])
                    out[sum_key] = pa.FixedSizeListArray.from_arrays(pa.array(sum_vec), dim)

        return out

    @override
    def compute_delta(self, source: dict[str, pa.Array], target: dict[str, pa.Array]) -> dict[str, pa.Array]:
        """Calculate the domain gap metric between source and target statistics.

        Args:
            source: Dataselection statistics from the source dataset.
            target: Dataselection statistics from the target dataset.

        Returns:
            Dictionary containing the calculated metric value.
        """
        metric = self.delta_metric

        if self.is_cmd:
            return self._compute_delta_cmd(source, target)

        if metric in {"klmvn_diag", "mmd_linear", "fid"}:
            return self._compute_delta_summary(source, target, metric)

        if metric == "wasserstein_1d":
            return self._compute_delta_wasserstein(source, target)

        if metric == "mmd_rbf":
            return self._compute_delta_mmd_rbf(source, target)

        if metric == "mmd_poly":
            return self._compute_delta_mmd_poly(source, target)

        if metric == "pad":
            return self._compute_delta_pad(source, target)

        return {
            "metric": pa.array([metric]),
            "note": pa.array(["unsupported metric or invalid inputs"]),
        }

    @staticmethod
    def _compute_mmd_linear(mean_src: np.ndarray, mean_tgt: np.ndarray) -> dict[str, pa.Array]:
        diff = mean_src - mean_tgt
        val = float(np.dot(diff, diff))
        return {"mmd_linear": pa.array([val], type=pa.float64())}

    def _compute_klmvn_diag(
        self,
        mean_src: np.ndarray,
        mean_tgt: np.ndarray,
        var_src: np.ndarray,
        var_tgt: np.ndarray,
    ) -> dict[str, pa.Array]:
        if self.klmvn_var_eps > 0:
            mean_var = 0.5 * (var_src.mean() + var_tgt.mean())
            var_src = var_src + self.klmvn_var_eps * mean_var
            var_tgt = var_tgt + self.klmvn_var_eps * mean_var
        term_var = np.sum(var_src / var_tgt - 1.0 - np.log(var_src / var_tgt))
        term_mean = np.sum((mean_tgt - mean_src) ** 2 / var_tgt)
        val = 0.5 * (term_var + term_mean)
        return {"klmvn_diag": pa.array([float(val)], type=pa.float64())}

    @staticmethod
    def _compute_fid(
        mean_src: np.ndarray,
        mean_tgt: np.ndarray,
        source: dict[str, pa.Array],
        target: dict[str, pa.Array],
        n_src: int,
        n_tgt: int,
        eps: float,
    ) -> dict[str, pa.Array]:
        from scipy.linalg import sqrtm

        sum_outer_src = _sum_fixed(source["__sum_outer__"])[0]
        sum_outer_tgt = _sum_fixed(target["__sum_outer__"])[0]
        embed_dim = int(np.sqrt(sum_outer_src.size))
        cov_src = (sum_outer_src.reshape(embed_dim, embed_dim) / n_src) - np.outer(mean_src, mean_src)
        cov_tgt = (sum_outer_tgt.reshape(embed_dim, embed_dim) / n_tgt) - np.outer(mean_tgt, mean_tgt)

        cov_src += eps * np.eye(embed_dim)
        cov_tgt += eps * np.eye(embed_dim)
        covmean = sqrtm(cov_src.dot(cov_tgt))
        if np.iscomplexobj(covmean):
            covmean = covmean.real

        diff = mean_src - mean_tgt
        fid = diff.dot(diff) + np.trace(cov_src) + np.trace(cov_tgt) - 2 * np.trace(covmean)
        return {"fid": pa.array([float(abs(fid))], type=pa.float64())}

    def _compute_delta_summary(
        self,
        source: dict[str, pa.Array],
        target: dict[str, pa.Array],
        metric: str,
    ) -> dict[str, pa.Array]:
        """Compute KLMVN, MMD-Linear, or FID from summary statistics.

        Args:
            source: Source dataset statistics.
            target: Target dataset statistics.
            metric: One of "klmvn_diag", "mmd_linear", "fid".

        Returns:
            Dictionary with the metric value.
        """
        need: set[str] = {"count", "__sum__"}
        if metric in {"klmvn_diag", "fid"}:
            need |= {"__sum_sq__"}
        if metric == "fid":
            need |= {"__sum_outer__"}
        for dataset_stats, name in ((source, "source"), (target, "target")):
            if not need.issubset(dataset_stats.keys()):
                return {
                    "metric": pa.array([metric]),
                    "note": pa.array([f"missing keys in {name}: {sorted(need)}"]),
                }

        n_src = _sum_scalar(source["count"])
        n_tgt = _sum_scalar(target["count"])
        if n_src <= 0 or n_tgt <= 0:
            return {
                "metric": pa.array([metric]),
                "note": pa.array(["empty summaries"]),
            }

        mean_src = _sum_fixed(source["__sum__"])[0] / n_src
        mean_tgt = _sum_fixed(target["__sum__"])[0] / n_tgt

        if metric == "mmd_linear":
            return self._compute_mmd_linear(mean_src, mean_tgt)

        var_src = np.maximum(_sum_fixed(source["__sum_sq__"])[0] / n_src - mean_src * mean_src, 1e-9)
        var_tgt = np.maximum(_sum_fixed(target["__sum_sq__"])[0] / n_tgt - mean_tgt * mean_tgt, 1e-9)

        if metric == "klmvn_diag":
            return self._compute_klmvn_diag(mean_src, mean_tgt, var_src, var_tgt)

        if metric == "fid":
            return self._compute_fid(mean_src, mean_tgt, source, target, n_src, n_tgt, self.epsilon)

        return {"metric": pa.array([metric]), "note": pa.array(["unreachable"])}

    def _compute_delta_wasserstein(
        self, source: dict[str, pa.Array], target: dict[str, pa.Array]
    ) -> dict[str, pa.Array]:
        """Compute 1D Wasserstein distance from histogram summaries.

        Args:
            source: Source dataset statistics.
            target: Target dataset statistics.

        The first ``summary.histogram.dims`` dimensions are compared, or all
        of them if the embedding is narrower; their number is returned with
        the score. Values outside ``summary.histogram.range`` were clipped
        into the edge bins, so the score is a lower bound of the gap; the
        share of clipped values on each side is returned with it.

        Returns:
            Dictionary with the wasserstein_1d value, the number of
            dimensions used (``wasserstein_1d_dims``) and the shares of
            values outside the range (``wasserstein_1d_outside_source``,
            ``wasserstein_1d_outside_target``).

        Raises:
            ValueError: If the source and target embeddings differ in width.
        """
        if "__hist_counts__" not in source or "__hist_counts__" not in target:
            return {
                "metric": pa.array(["wasserstein_1d"]),
                "note": pa.array(["missing hist_counts"]),
            }
        self._check_same_width(source, target)
        h_src = np.asarray(source["__hist_counts__"].values.to_numpy(), dtype=np.int64)
        h_tgt = np.asarray(target["__hist_counts__"].values.to_numpy(), dtype=np.int64)
        bins = self.hist_bins
        use_dims = h_src.size // bins
        if h_src.size != h_tgt.size or h_src.size != bins * use_dims:
            return {
                "metric": pa.array(["wasserstein_1d"]),
                "note": pa.array(["hist_counts length mismatch"]),
            }
        width = (self.hist_range[1] - self.hist_range[0]) / bins
        total = 0.0
        used = 0
        for j in range(use_dims):
            h_src_slice = h_src[j * bins : (j + 1) * bins].astype(np.float64)
            h_tgt_slice = h_tgt[j * bins : (j + 1) * bins].astype(np.float64)
            if h_src_slice.sum() == 0 and h_tgt_slice.sum() == 0:
                continue
            prob_src = h_src_slice / max(1.0, h_src_slice.sum())
            prob_tgt = h_tgt_slice / max(1.0, h_tgt_slice.sum())
            cdf_src = np.cumsum(prob_src)
            cdf_tgt = np.cumsum(prob_tgt)
            total += float(np.sum(np.abs(cdf_src - cdf_tgt)) * width)
            used += 1
        val = total / max(1, used)
        return {
            "wasserstein_1d": pa.array([val], type=pa.float64()),
            "wasserstein_1d_dims": pa.array([use_dims], type=pa.int64()),
            "wasserstein_1d_outside_source": pa.array([_outside_share(source, h_src)], type=pa.float64()),
            "wasserstein_1d_outside_target": pa.array([_outside_share(target, h_tgt)], type=pa.float64()),
        }

    def _check_same_width(self, source: dict[str, pa.Array], target: dict[str, pa.Array]) -> None:
        """Raise when the source and target embeddings differ in width."""
        if "__sum__" not in source or "__sum__" not in target:
            return
        widths = (source["__sum__"].type.list_size, target["__sum__"].type.list_size)
        if widths[0] != widths[1]:
            raise ValueError(
                f"[{self.name}] wasserstein_1d compares embeddings of one width: "
                f"the source '{self.embedding_col}' is {widths[0]} wide, the target {widths[1]} wide"
            )

    def _compute_delta_mmd_rbf(self, source: dict[str, pa.Array], target: dict[str, pa.Array]) -> dict[str, pa.Array]:
        """Compute MMD with RBF kernel from stored embeddings.

        Args:
            source: Source dataset statistics including "__emb__".
            target: Target dataset statistics including "__emb__".

        Returns:
            Dictionary with mmd_rbf value.
        """
        if "__emb__" not in source or "__emb__" not in target:
            return {
                "metric": pa.array(["mmd_rbf"]),
                "note": pa.array([_MISSING_EMB_MSG]),
            }
        src = to_float64_matrix(source["__emb__"], self.embedding_col)
        tgt = to_float64_matrix(target["__emb__"], self.embedding_col)
        gamma = float(self.kernel_params.get("gamma", 1.0))
        val = _mmd_rbf(src, tgt, gamma)
        return {"mmd_rbf": pa.array([val], type=pa.float64())}

    def _compute_delta_mmd_poly(self, source: dict[str, pa.Array], target: dict[str, pa.Array]) -> dict[str, pa.Array]:
        """Compute MMD with polynomial kernel from stored embeddings.

        Args:
            source: Source dataset statistics including "__emb__".
            target: Target dataset statistics including "__emb__".

        Returns:
            Dictionary with mmd_poly value.
        """
        if "__emb__" not in source or "__emb__" not in target:
            return {
                "metric": pa.array(["mmd_poly"]),
                "note": pa.array([_MISSING_EMB_MSG]),
            }
        src = to_float64_matrix(source["__emb__"], self.embedding_col)
        tgt = to_float64_matrix(target["__emb__"], self.embedding_col)
        degree = float(self.kernel_params.get("degree", 3.0))
        gamma = float(self.kernel_params.get("gamma", 1.0))
        coefficient0 = float(self.kernel_params.get("coefficient0", 1.0))
        val = _mmd_poly(src, tgt, degree, gamma, coefficient0)
        return {"mmd_poly": pa.array([val], type=pa.float64())}

    def _compute_delta_pad(self, source: dict[str, pa.Array], target: dict[str, pa.Array]) -> dict[str, pa.Array]:
        """Compute Proxy A-Distance from stored embeddings.

        Args:
            source: Source dataset statistics including "__emb__".
            target: Target dataset statistics including "__emb__".

        Returns:
            Dictionary with pad value.
        """
        if "__emb__" not in source or "__emb__" not in target:
            return {
                "metric": pa.array(["pad"]),
                "note": pa.array([_MISSING_EMB_MSG]),
            }
        src = to_float64_matrix(source["__emb__"], self.embedding_col)
        tgt = to_float64_matrix(target["__emb__"], self.embedding_col)
        seed = self.compute_seed if self.compute_seed is not None else 42
        val = _pad_distance(src, tgt, self.pad_evaluator, seed)
        return {"pad": pa.array([val], type=pa.float64())}

    def _compute_delta_cmd(self, source: dict[str, pa.Array], target: dict[str, pa.Array]) -> dict[str, pa.Array]:
        """Compute Central Moment Discrepancy between source and target.

        For each embedding column, computes per-dimension raw moments from
        the power sums, converts them to central moments (the mean for
        order 1), and compares source and target with the Euclidean
        distance between the length-D moment vectors, one per order.  The
        score therefore grows with the embedding width (about sqrt(D)):
        compare cmd values only across runs on the same embedding.
        Columns are combined with a weighted average:
            layer_loss = (1/k) * sum(||cm_src[t] - cm_tgt[t]||_2 for t in 1..k)
            cmd = sum(weight * layer_loss) / sum(weights)

        Args:
            source: Source dataset statistics including cmd_{col}_n and
                    __cmd_{col}_sum_{j}__ for j=1..k.
            target: Target dataset statistics (same keys as source).

        Returns:
            Dictionary with cmd value.
        """
        total_loss = 0.0
        total_weight = 0.0
        debug_data: dict[str, np.ndarray] | None = {} if _debug_enabled() else None

        for col, weight in zip(self.cmd_embedding_cols, self.cmd_feature_weights, strict=True):
            if weight == 0:
                continue

            layer_result = self._compute_layer_cmd(col, source, target, debug_data)
            if layer_result is None:
                continue

            layer_loss, layer_debug = layer_result
            total_weight += weight
            total_loss += weight * layer_loss

            if debug_data is not None and layer_debug is not None:
                debug_data.update(layer_debug)

        if debug_data is not None:
            tmp_path = str(Path(tempfile.gettempdir()) / f"debug_moments_{os.getpid()}.npz")
            np.savez_compressed(tmp_path, **debug_data)  # type: ignore[arg-type]

        if total_weight == 0:
            return {
                "metric": pa.array(["cmd"]),
                "note": pa.array(["no valid layers"]),
            }

        final_loss = total_loss / total_weight
        return {"cmd": pa.array([final_loss], type=pa.float64())}

    def _collect_raw_moments(
        self,
        col: str,
        source: dict[str, pa.Array],
        target: dict[str, pa.Array],
        all_j: list[int],
        n_src: int,
        n_tgt: int,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Collect raw moments from power sums for a single layer.

        Args:
            col: Layer column name.
            source: Source statistics.
            target: Target statistics.
            all_j: List of moment orders.
            n_src: Number of source samples.
            n_tgt: Number of target samples.

        Returns:
            Tuple of (src_raw, tgt_raw) moment lists.
        """
        src_raw: list[np.ndarray] = []
        tgt_raw: list[np.ndarray] = []
        for j in all_j:
            src_sum, _ = _sum_fixed(source[f"__cmd_{col}_sum_{j}__"])
            tgt_sum, _ = _sum_fixed(target[f"__cmd_{col}_sum_{j}__"])
            src_raw.append(src_sum / n_src)
            tgt_raw.append(tgt_sum / n_tgt)
        return src_raw, tgt_raw

    def _compute_cmd_loss(
        self,
        src_raw: list[np.ndarray],
        tgt_raw: list[np.ndarray],
        mu_src: np.ndarray,
        mu_tgt: np.ndarray,
    ) -> float:
        """Convert raw moments to central moments and compute CMD distance.

        Moments are per dimension (vectors of length D).  For each order,
        the source/target difference is measured with the Euclidean norm
        over the D dimensions; the k per-order distances are averaged.

        Args:
            src_raw: Source raw moments.
            tgt_raw: Target raw moments.
            mu_src: Source mean.
            mu_tgt: Target mean.

        Returns:
            Layer CMD loss value.
        """
        src_cm: list[np.ndarray] = [mu_src]
        tgt_cm: list[np.ndarray] = [mu_tgt]
        for order in range(2, self.cmd_k + 1):
            cm_src = np.zeros_like(mu_src)
            cm_tgt = np.zeros_like(mu_tgt)
            for i in range(order + 1):
                coefficient = float(comb(order, i))
                if i == 0:
                    raw_src = np.array(1.0)
                    raw_tgt = np.array(1.0)
                else:
                    raw_src = src_raw[i - 1]
                    raw_tgt = tgt_raw[i - 1]
                cm_src += coefficient * raw_src * ((-mu_src) ** (order - i))
                cm_tgt += coefficient * raw_tgt * ((-mu_tgt) ** (order - i))
            src_cm.append(cm_src)
            tgt_cm.append(cm_tgt)
        layer_loss = 0.0
        for t in range(self.cmd_k):
            diff = src_cm[t] - tgt_cm[t]
            dist = float(np.sqrt(np.sum(diff**2)))
            layer_loss += dist
        layer_loss /= self.cmd_k
        return layer_loss

    def _compute_layer_cmd(
        self,
        col: str,
        source: dict[str, pa.Array],
        target: dict[str, pa.Array],
        debug_data: dict[str, np.ndarray] | None = None,
    ) -> tuple[float, dict[str, np.ndarray]] | None:
        """Compute CMD loss for a single embedding layer.

        Args:
            col: Layer column name.
            source: Source statistics.
            target: Target statistics.
            debug_data: Optional debug dict to populate.

        Returns:
            Tuple of (layer_loss, debug_entries) or None if layer is invalid.
        """
        n_src_key = f"cmd_{col}_n"
        n_tgt_key = f"cmd_{col}_n"
        if n_src_key not in source or n_tgt_key not in target:
            return None

        n_src = int(source[n_src_key].to_numpy()[0])
        n_tgt = int(target[n_tgt_key].to_numpy()[0])
        if n_src <= 0 or n_tgt <= 0:
            return None

        all_j = list(range(1, self.cmd_k + 1))
        if not all(f"__cmd_{col}_sum_{j}__" in source and f"__cmd_{col}_sum_{j}__" in target for j in all_j):
            return None

        src_raw, tgt_raw = self._collect_raw_moments(col, source, target, all_j, n_src, n_tgt)

        layer_debug: dict[str, np.ndarray] = {}
        if debug_data is not None:
            layer_key = col
            for prefix in ["image_embedding_cmd_", "image_embedding_"]:
                if col.startswith(prefix):
                    layer_key = col[len(prefix) :]
                    break
            layer_debug[f"{layer_key}/mean_src"] = src_raw[0]
            layer_debug[f"{layer_key}/mean_tgt"] = tgt_raw[0]
            layer_debug[f"{layer_key}/raw_moment2_src"] = src_raw[1]
            layer_debug[f"{layer_key}/raw_moment2_tgt"] = tgt_raw[1]
            layer_debug[f"{layer_key}/n_src"] = np.array([n_src], dtype=np.int64)
            layer_debug[f"{layer_key}/n_tgt"] = np.array([n_tgt], dtype=np.int64)

        mu_src = src_raw[0]
        mu_tgt = tgt_raw[0]
        layer_loss = self._compute_cmd_loss(src_raw, tgt_raw, mu_src, mu_tgt)
        return (layer_loss, layer_debug)
