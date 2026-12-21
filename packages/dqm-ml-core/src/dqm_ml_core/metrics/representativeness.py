"""Representativeness metric processor for evaluating distribution fit.

This module contains the RepresentativenessProcessor class that evaluates
how well a dataset represents a target statistical distribution using
various statistical tests. The target is a theoretical distribution
(``normal`` / ``uniform``) or a set of reference histograms given to the
processor (custom mode).
"""

import json
import logging
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
from scipy import stats

# COMPATIBILITY : from typing import Any, override # When support of 3.11 will be removed
from typing_extensions import override

from dqm_ml_core.api.metrics_processor import MetricsProcessor
from dqm_ml_core.models.dataloaders import SeriesConfig
from dqm_ml_core.models.processors import InterpretationConfig, RepresentativenessProcessorConfig
from dqm_ml_core.utils.histogram import HistogramRecord, clipped_histogram, to_numeric_series
from dqm_ml_core.utils.matching import has_pattern

logger = logging.getLogger(__name__)


class RepresentativenessProcessor(MetricsProcessor):
    """Evaluates how well the dataset represents a target statistical distribution.

    This processor runs statistical tests on binned values to compare the observed
    distribution of numerical columns against a theoretical target distribution
    (Normal or Uniform), or against reference histograms (custom mode): the
    reference's bin edges are adopted and the expected counts are
    ``counts_ref * total_obs / total_ref``.

    Supported Metrics:
      - Chi-square: Goodness-of-fit test for categorical/binned data.
      - Kolmogorov-Smirnov (KS): Non-parametric test for continuous distributions (approximated via sampling).
      - Shannon Entropy: Measures the information diversity of the binned data.
      - GRTE (Geometric Representativeness Trajectory Error): Measures the exponential gap
        between observed and theoretical entropy.

    The processor uses a streaming architecture:
    - Batch level: Computes partial calculus.
    - Dataset level: Aggregates histograms and performs final statistical tests.
    """

    # Configuration constants - can be overridden in config
    DEFAULT_ALPHA = 0.05  # Significance level for statistical tests
    DEFAULT_SHANNON_ENTROPY_THRESHOLD = 2.0  # Threshold for high/low diversity interpretation
    DEFAULT_GRTE_THRESHOLD = 0.5  # Threshold for high/low representativeness interpretation
    DEFAULT_KS_SAMPLE_SIZE = 500  # Maximum sample size for KS test
    DEFAULT_KS_MIN_SAMPLE_SIZE = 50  # Minimum sample size for KS test
    DEFAULT_KS_SAMPLE_DIVISOR = 20  # Divisor for calculating sample size per batch
    DEFAULT_EPSILON = 1e-9  # Small value to avoid division by zero

    def __init__(
        self,
        name: str = "representativeness",
        config: dict[str, Any] | None = None,
    ) -> None:
        """Initialize the representativeness processor.

        Args:
            name: Name of the processor.
            config: Configuration dictionary containing:
                - input_columns: List of columns to analyze.
                - metrics: List of metrics to compute (default: all supported).
                - bins: Number of bins for histograms (default: 10).
                - distribution: Target distribution ("normal", "uniform" or "custom").
                - reference: With "custom", the reference histograms
                  (``[{column, edges, counts}]``).
                - alpha: Significance level (default: 0.05).
                - distribution_params: Dictionary of params (e.g., mean, std, min, max).
        """
        super().__init__(name, config)
        self.name = name
        cfg = RepresentativenessProcessorConfig.model_validate({**self.config, "name": self.name})
        self._init_from_cfg(cfg)

        # Built on first use, once the job has set compute_seed.
        self._rng_state: np.random.Generator | None = None

        self._bin_edges: dict[str, np.ndarray] = {}
        self._bin_params: dict[str, dict[str, float]] = {}  # caching for _compute_expected_counts
        self._initialized: bool = False

        # custom mode: reference histograms (never cleared by reset()) and resolved columns
        self._reference: dict[str, HistogramRecord] | None = None
        self._resolved_columns: list[str] | None = None
        if cfg.distribution == "custom" and cfg.reference:
            self._use_reference(
                {
                    r.column: HistogramRecord(
                        column=r.column,
                        edges=np.asarray(r.edges, dtype=np.float64),
                        counts=np.asarray(r.counts, dtype=np.int64),
                    )
                    for r in cfg.reference
                }
            )

    def _set_optional_sub_config(self, cfg: RepresentativenessProcessorConfig) -> None:
        self.bins = cfg.histogram.bins if cfg.histogram else 10
        self.shannon_entropy_threshold = (
            cfg.shannon.threshold if cfg.shannon else self.DEFAULT_SHANNON_ENTROPY_THRESHOLD
        )
        self.grte_threshold = cfg.grte.threshold if cfg.grte else self.DEFAULT_GRTE_THRESHOLD
        self.grte_scaling_factor = cfg.grte.scaling_factor if cfg.grte else -2.0
        self.ks_sample_size = cfg.ks.sample_size if cfg.ks else self.DEFAULT_KS_SAMPLE_SIZE
        self.ks_min_sample_size = cfg.ks.min_sample_size if cfg.ks else self.DEFAULT_KS_MIN_SAMPLE_SIZE
        self.ks_sample_divisor = cfg.ks.sample_divisor if cfg.ks else self.DEFAULT_KS_SAMPLE_DIVISOR
        self.interpretation_thresholds = (cfg.interpretation or InterpretationConfig()).model_dump()

    @staticmethod
    def _parse_distribution_params(
        cfg: RepresentativenessProcessorConfig,
    ) -> dict[str, dict[str, float]]:
        dist_params: dict[str, dict[str, float]] = {}
        if not cfg.distribution_params:
            return dist_params
        for p in cfg.distribution_params:
            dd: dict[str, float] = {}
            if p.mean is not None:
                dd["mean"] = p.mean
            if p.std is not None:
                dd["std"] = p.std
            if p.min is not None:
                dd["min"] = p.min
            if p.max is not None:
                dd["max"] = p.max
            dist_params[p.column] = dd
        return dist_params

    def _init_from_cfg(self, cfg: RepresentativenessProcessorConfig) -> None:
        self.metrics: list[str] = list(cfg.metrics)
        self._set_optional_sub_config(cfg)
        self.distribution: str = cfg.distribution
        self.mean_std_estimation = cfg.mean_std_estimation
        self.expected_counts_method = cfg.expected_counts_method
        self.alpha = cfg.alpha
        self.epsilon = cfg.epsilon
        self.dist_params = self._parse_distribution_params(cfg)
        if self.dist_params and self.mean_std_estimation != "user_provided":
            logger.warning(
                "[%s] mean_std_estimation is %s: distribution_params is only read with user_provided and is ignored",
                self.name,
                self.mean_std_estimation,
            )
            self.dist_params = {}
        self._params_checked = False

    @override
    def generated_metrics(self) -> list[str]:
        """Return the list of metric columns that will be generated.

        Returns:
            List of output metric column names
        """
        # TODO : manage output metrics names with configuration
        # for now we follow a fixed naming convention
        metrics: list[str] = []
        test_outputs = ("p_value", "statistic", "interpretation")
        for col in self._columns():
            if "chi-square" in self.metrics:
                metrics.extend(f"{col}_chi-square_{name}" for name in test_outputs)
            if "kolmogorov-smirnov" in self.metrics:
                metrics.extend(f"{col}_kolmogorov-smirnov_{name}" for name in test_outputs)
            if "shannon-entropy" in self.metrics:
                metrics.extend((f"{col}_shannon-entropy_entropy", f"{col}_shannon-entropy_interpretation"))
            if "grte" in self.metrics:
                metrics.extend((f"{col}_grte_grte_value", f"{col}_grte_interpretation"))

        return metrics

    def _columns(self) -> list[str]:
        """Return the analyzed columns: resolved once per selection in custom mode, else on each batch."""
        if self._resolved_columns is not None:
            return self._resolved_columns
        return self.analyzed_columns()

    # custom mode: comparison against reference histograms

    def _use_reference(self, reference: dict[str, HistogramRecord]) -> None:
        """Compare against ``reference`` instead of a theoretical distribution.

        Called at construction with the ``reference`` of the configuration.
        The reference's bin edges are adopted. ``kolmogorov-smirnov`` is
        rejected: it needs the reference's values, not its histogram. For
        literal ``columns.input``, checks that the inputs and the reference
        columns match; wildcard inputs are checked on the first batch.

        Args:
            reference: Reference histogram per column.

        Raises:
            ValueError: If the reference does not match the configuration.
        """
        if "kolmogorov-smirnov" in self.metrics:
            raise ValueError(
                f"[{self.name}] 'kolmogorov-smirnov' cannot be computed against reference histograms: "
                "it needs the reference's values. List 'metrics:' without it "
                "(e.g. [chi-square, grte, shannon-entropy])."
            )
        self.distribution = "custom"
        self._reference = dict(reference)
        self._bin_edges = self._reference_edges()
        if self._has_literal_columns():
            self._check_reference_columns(list(self.input_columns))
            self._resolved_columns = list(self.input_columns)

    def _has_literal_columns(self) -> bool:
        """Return True when the input columns are known before reading data (no wildcard, no exclude)."""
        return (
            bool(self.input_columns)
            and not any(has_pattern(c) for c in self.input_columns)
            and not (self.exclude_columns)
        )

    def _require_reference(self) -> dict[str, HistogramRecord]:
        """Return the reference histograms or fail with a clear message."""
        if self._reference is None:
            raise ValueError(
                f"[{self.name}] the custom mode needs its reference histograms before any batch is processed"
            )
        return self._reference

    def _reference_edges(self) -> dict[str, np.ndarray]:
        """Return the reference bin edges per column."""
        return {col: record.edges for col, record in self._require_reference().items()}

    def _reference_record(self, col: str) -> HistogramRecord:
        """Return the reference histogram of ``col``."""
        return self._require_reference()[col]

    def _check_reference_columns(self, columns: list[str]) -> None:
        """Check that the reference covers ``columns`` and holds no other column.

        Args:
            columns: Resolved input column names.

        Raises:
            ValueError: Listing the columns without a reference histogram, or
                the reference columns that are not compared.
        """
        reference = self._require_reference()
        missing = [c for c in columns if c not in reference]
        if missing:
            raise ValueError(
                f"[{self.name}] column(s) {missing} not found in the reference "
                f"(columns in the reference: {sorted(reference)})"
            )
        extra = [c for c in reference if c not in columns]
        if extra:
            raise ValueError(
                f"[{self.name}] the reference has entries for column(s) {extra} that are not compared "
                f"(compared columns: {columns})"
            )

    @override
    def select_columns(self, batch: pa.RecordBatch, prev_features: dict[str, pa.Array]) -> dict[str, pa.Array]:
        """Select input columns; in custom mode, resolve and check wildcard inputs on the first batch.

        Args:
            batch: The input pyarrow RecordBatch.
            prev_features: Features already computed by preceding processors.

        Returns:
            A dictionary mapping column names to pyarrow Arrays.
        """
        if self.distribution == "custom" and self._resolved_columns is None:
            self._require_reference()
            available = list(dict.fromkeys([*batch.schema.names, *prev_features]))
            resolved = self.resolve_input(available)
            self._check_reference_columns(resolved)
            self._resolved_columns = resolved
        return super().select_columns(batch, prev_features)

    # utils functions
    # Shared with the distribution processor (same numeric conversion on both sides).
    _convert_column_to_numeric = staticmethod(to_numeric_series)

    def _compute_batch_ks_sample(self, numeric_values: pd.Series) -> np.ndarray | None:
        """Compute a random KS sample from numeric values if KS is enabled.

        Args:
            numeric_values: Numeric pandas Series from a batch.

        Returns:
            Sampled numpy array, or None if no sampling is needed.
        """
        if "kolmogorov-smirnov" not in self.metrics:
            return None

        sample_per_batch = min(
            self.ks_sample_size,
            max(
                self.ks_min_sample_size,
                len(numeric_values) // self.ks_sample_divisor,
            ),
        )
        if len(numeric_values) > sample_per_batch:
            sample_indices = self._rng.choice(len(numeric_values), sample_per_batch, replace=False)
            return np.asarray(numeric_values.iloc[sample_indices])
        return np.asarray(numeric_values)

    @override
    def compute_batch_metric(self, features: dict[str, pa.Array]) -> dict[str, pa.Array]:
        """Compute partial histogram statistics per batch for streaming aggregation.

        Args:
            features: Dictionary of column arrays from this batch.

        Returns:
            Dictionary containing:
                - {col}_count: Total valid numeric values.
                - {col}_hist: Histogram counts.
                - {col}_ks_sample: Random subset of data for KS test.
                - {col}_moments: With ``from_all_data``, the batch's
                  (count, mean, M2) for normal, (count, min, max) for uniform.
        """
        if self.distribution == "custom":
            return self._compute_custom_batch_metric(features)

        batch_metrics = {}
        self._check_params_columns()

        for col in self._columns():
            if col not in features:
                logger.warning(f"[{self.name}] column '{col}' not found in batch")
                continue

            numeric_values = self._convert_column_to_numeric(features[col])
            if numeric_values is None:
                logger.warning(f"[{self.name}] column '{col}' has no valid numeric values in this batch")
                continue

            if not self._initialized or col not in self._bin_edges:
                self._initialize_bin_edges(numeric_values.to_numpy(), col)

            edges = self._bin_edges[col]
            hist_counts = np.histogram(numeric_values, bins=edges)[0].astype(np.int64)

            batch_metrics[f"{col}_count"] = pa.array([len(numeric_values)], type=pa.int64())
            batch_metrics[f"{col}_hist"] = pa.FixedSizeListArray.from_arrays(
                hist_counts, list_size=hist_counts.shape[0]
            )

            ks_sample = self._compute_batch_ks_sample(numeric_values)
            if ks_sample is not None:
                batch_metrics[f"{col}_ks_sample"] = pa.array(ks_sample.tolist(), type=pa.float64())

            if self.mean_std_estimation == "per_batch":
                batch_metrics.update(self._per_batch_expected(col, numeric_values.to_numpy(dtype=np.float64)))
            elif self.mean_std_estimation == "from_all_data":
                moments = self.batch_moments(numeric_values.to_numpy(dtype=np.float64), self.distribution)
                batch_metrics[f"{col}_moments"] = pa.FixedSizeListArray.from_arrays(
                    pa.array(moments, type=pa.float64()), list_size=moments.shape[0]
                )

        if not self._initialized and batch_metrics:
            self._initialized = True

        return batch_metrics

    def _compute_custom_batch_metric(self, features: dict[str, pa.Array]) -> dict[str, pa.Array]:
        """Count each column on the reference edges, clipping out-of-range values (custom mode).

        Args:
            features: Dictionary of column arrays from this batch.

        Returns:
            Per column: ``{col}_count``, ``{col}_hist``, ``{col}_underflow``,
            ``{col}_overflow``.
        """
        self._require_reference()
        batch_metrics: dict[str, pa.Array] = {}
        for col in self._columns():
            if col not in features:
                logger.warning(f"[{self.name}] column '{col}' not found in batch")
                continue
            numeric_values = to_numeric_series(features[col])
            if numeric_values is None:
                logger.warning(f"[{self.name}] column '{col}' has no valid numeric values in this batch")
                continue
            values = numeric_values.to_numpy(dtype=np.float64)
            hist = clipped_histogram(values, self._bin_edges[col])
            batch_metrics[f"{col}_count"] = pa.array([values.shape[0]], type=pa.int64())
            batch_metrics[f"{col}_hist"] = pa.FixedSizeListArray.from_arrays(
                pa.array(hist.counts, type=pa.int64()), list_size=hist.counts.shape[0]
            )
            batch_metrics[f"{col}_underflow"] = pa.array([hist.underflow], type=pa.int64())
            batch_metrics[f"{col}_overflow"] = pa.array([hist.overflow], type=pa.int64())
        return batch_metrics

    def _batch_loc_scale(self, values: np.ndarray) -> tuple[float, float]:
        """Return the batch's own (loc, scale): (mean, std) for normal, (min, max - min) for uniform."""
        values = values[np.isfinite(values)]
        if values.shape[0] == 0:
            values = np.array([0.0])
        if self.distribution == "normal":
            std = float(np.std(values, ddof=0))
            return float(np.mean(values)), std if std > 0.0 else self.epsilon
        low, high = float(np.min(values)), float(np.max(values))
        return low, high - low if high > low else self.epsilon

    def _per_batch_expected(self, col: str, values: np.ndarray) -> dict[str, pa.Array]:
        """Expected counts of one batch on the shared bins, from the batch's own parameters (``per_batch``).

        Args:
            col: Column name.
            values: The batch's numeric values.

        Returns:
            ``{col}_expected`` (counts per bin), ``{col}_loc`` and ``{col}_scale``
            (the batch's parameters, read by the KS mixture).
        """
        loc, scale = self._batch_loc_scale(values)
        expected = self._expected_counts(loc, scale, values.shape[0], self._bin_edges[col])
        return {
            f"{col}_expected": pa.FixedSizeListArray.from_arrays(
                pa.array(expected, type=pa.float64()), list_size=expected.shape[0]
            ),
            f"{col}_loc": pa.array([loc], type=pa.float64()),
            f"{col}_scale": pa.array([scale], type=pa.float64()),
        }

    @staticmethod
    def batch_moments(values: np.ndarray, distribution: str) -> np.ndarray:
        """Summarize one batch for ``from_all_data``, over its finite values.

        Args:
            values: The batch's numeric values.
            distribution: ``normal`` or ``uniform``.

        Returns:
            ``[count, mean, M2]`` (M2: sum of squared deviations from the mean)
            for ``normal``; ``[count, min, max]`` for ``uniform``. An empty
            batch gives ``[0, 0, 0]`` and ``[0, inf, -inf]``.
        """
        values = values[np.isfinite(values)]
        count = float(values.shape[0])
        if distribution == "normal":
            if count == 0:
                return np.array([0.0, 0.0, 0.0])
            mean = float(np.mean(values))
            return np.array([count, mean, float(np.sum((values - mean) ** 2))])
        if count == 0:
            return np.array([0.0, np.inf, -np.inf])
        return np.array([count, float(np.min(values)), float(np.max(values))])

    @staticmethod
    def merge_moments(moments: np.ndarray, distribution: str) -> np.ndarray:
        """Merge the per-batch summaries of :meth:`batch_moments` into the summary of all the batches.

        ``normal``: pairwise update of the count, mean and M2 (Chan et al.,
        1983), exact up to rounding; ``uniform``: the sum of the
        counts, the min of the mins and the max of the maxes.

        Args:
            moments: One row per batch, as returned by :meth:`batch_moments`.
            distribution: ``normal`` or ``uniform``.

        Returns:
            The merged ``[count, mean, M2]`` or ``[count, min, max]``.
        """
        rows = np.asarray(moments, dtype=np.float64).reshape(-1, 3)
        if distribution != "normal":
            return np.array([rows[:, 0].sum(), rows[:, 1].min(), rows[:, 2].max()])
        count, mean, m2 = 0.0, 0.0, 0.0
        for n_b, mean_b, m2_b in rows:
            if n_b == 0:
                continue
            total = count + n_b
            delta = mean_b - mean
            mean += delta * n_b / total
            m2 += m2_b + delta * delta * count * n_b / total
            count = total
        return np.array([count, mean, m2])

    def _all_data_loc_scale(self, col: str, batch_metrics: dict[str, pa.Array]) -> tuple[float, float]:
        """Return the target's (loc, scale) from the merged summaries of every batch (``from_all_data``)."""
        rows = np.asarray(batch_metrics[f"{col}_moments"].to_numpy(zero_copy_only=False))
        count, first, second = self.merge_moments(np.stack(list(rows)), self.distribution)
        if count == 0:
            return 0.0, self.epsilon
        if self.distribution == "normal":
            std = float(np.sqrt(second / count))
            return float(first), std if std > 0.0 else self.epsilon
        return float(first), float(second - first) if second > first else self.epsilon

    def _check_params_columns(self) -> None:
        """Refuse a ``distribution_params`` row on a column the processor does not analyze (once)."""
        if self._params_checked:
            return
        self._params_checked = True
        unknown = sorted(set(self.dist_params) - set(self._columns()))
        if unknown:
            raise ValueError(
                f"[{self.name}] distribution_params has rows for {unknown}, which are not "
                f"analyzed (columns: {self._columns()}): remove them or add the columns to columns.input"
            )

    def _get_normal_init_params(self, col: str, sample_data: np.ndarray) -> tuple[float, float]:
        col_params = self.dist_params.get(col, {})
        if self.mean_std_estimation == "user_provided":
            if "mean" not in col_params or "std" not in col_params:
                raise ValueError(
                    f"[{self.name}] user_provided strategy requires 'mean' and 'std' "
                    f"in distribution_params for column '{col}'"
                )
            mean = float(col_params["mean"])
            std = float(col_params["std"])
        else:
            mean = float(col_params.get("mean", np.mean(sample_data)))
            std = float(col_params.get("std", np.std(sample_data, ddof=0)))
        std = std if std > 0.0 else self.epsilon
        return mean, std

    def _get_uniform_init_params(self, col: str, sample_data: np.ndarray) -> tuple[float, float]:
        col_params = self.dist_params.get(col, {})
        if self.mean_std_estimation == "user_provided":
            if "min" not in col_params or "max" not in col_params:
                raise ValueError(
                    f"[{self.name}] user_provided strategy requires 'min' and 'max' "
                    f"in distribution_params for column '{col}'"
                )
            min_val = float(col_params["min"])
            max_val = float(col_params["max"])
        else:
            min_val = float(col_params.get("min", np.min(sample_data)))
            max_val = float(col_params.get("max", np.max(sample_data)))
        if max_val <= min_val:
            max_val = min_val + self.epsilon
        return min_val, max_val

    def _initialize_bin_edges(self, sample_data: np.ndarray, col: str) -> None:
        sample_data = sample_data[np.isfinite(sample_data)]
        if len(sample_data) == 0:
            sample_data = np.array([0.0])
        if self.distribution == "normal":
            mean, std = self._get_normal_init_params(col, sample_data)
            edges = self._bin_edges_normal(mean, std, self.bins)
            self._bin_params[col] = {"mean": mean, "std": std}
        else:
            min_val, max_val = self._get_uniform_init_params(col, sample_data)
            edges = self._bin_edges_uniform(min_val, max_val, self.bins, sample_data)
        self._bin_edges[col] = edges

    def _aggregate_column_metrics(
        self, batch_metrics: dict[str, pa.Array], col: str
    ) -> tuple[int, np.ndarray, np.ndarray] | None:
        """Aggregate histogram and count for a single column across all batches.

        Args:
            batch_metrics: Dictionary of batch-level metrics.
            col: Column name.

        Returns:
            Tuple of (total_count, obs_counts, edges) or None if aggregation fails.
        """
        count_key = f"{col}_count"
        hist_key = f"{col}_hist"
        if count_key not in batch_metrics or hist_key not in batch_metrics:
            logger.warning(f"[{self.name}] no batch metrics for column '{col}'")
            return None

        hist_batch_arrays = np.asarray(batch_metrics[hist_key].to_numpy(zero_copy_only=False))
        if hist_batch_arrays.shape[0] == 0:
            logger.warning(f"[{self.name}] no histogram batch for '{col}'")
            return None

        total_count = int(np.sum(batch_metrics[count_key].to_numpy()))
        hist_arrays = hist_batch_arrays[0].copy()
        for batch_hist in hist_batch_arrays[1:]:
            hist_arrays += batch_hist
        obs_counts = hist_arrays.astype(float)

        if total_count <= 0 or obs_counts.sum() <= 0:
            logger.warning(f"[{self.name}] no valid data for column '{col}'")
            return None

        if col not in self._bin_edges:
            logger.warning(f"[{self.name}] no bin edges for column '{col}' - skipping")
            return None

        return total_count, obs_counts, self._bin_edges[col]

    def _target(self) -> Any:
        """Return the scipy distribution of the target (``norm`` or ``uniform``)."""
        return stats.norm if self.distribution == "normal" else stats.uniform

    def _dataset_loc_scale(self, col: str, edges: np.ndarray) -> tuple[float, float]:
        """Return the target's (loc, scale) for the modes that use one set of parameters.

        ``user_provided`` reads ``distribution_params``; ``from_first_batch``
        reads the first batch's mean/std (normal) or the finite bin range (uniform).
        """
        col_params = self.dist_params.get(col, {})
        if self.distribution == "normal":
            if self.mean_std_estimation == "user_provided":
                mean, std = float(col_params["mean"]), float(col_params["std"])
            else:
                mean, std = self._bin_params[col]["mean"], self._bin_params[col]["std"]
            return mean, std if std > 0.0 else self.epsilon
        min_val = float(col_params.get("min", edges[1]))
        max_val = float(col_params.get("max", edges[-2]))
        return min_val, max_val - min_val

    def _expected_counts(self, loc: float, scale: float, count: int, edges: np.ndarray) -> np.ndarray:
        """Expected counts of ``count`` values of the target (loc, scale) on ``edges``."""
        target = self._target()
        if self.expected_counts_method == "cdf":
            probs = target.cdf(edges[1:], loc, scale) - target.cdf(edges[:-1], loc, scale)
            return np.asarray(probs * count, dtype=np.float64)
        draws = target.rvs(loc, scale, size=count, random_state=self._rng)
        return np.asarray(np.histogram(draws, bins=edges)[0], dtype=np.float64)

    def _compute_expected_counts(
        self,
        col: str,
        batch_metrics: dict[str, pa.Array],
        total_count: int,
        edges: np.ndarray,
    ) -> np.ndarray:
        if self.mean_std_estimation == "per_batch":
            per_batch = np.asarray(batch_metrics[f"{col}_expected"].to_numpy(zero_copy_only=False))
            return np.asarray(np.stack(list(per_batch)).sum(axis=0), dtype=np.float64)
        if self.mean_std_estimation == "from_all_data":
            loc, scale = self._all_data_loc_scale(col, batch_metrics)
            return self._expected_counts(loc, scale, total_count, edges)
        loc, scale = self._dataset_loc_scale(col, edges)
        return self._expected_counts(loc, scale, total_count, edges)

    def _ks_reference_cdf(self, col: str, batch_metrics: dict[str, pa.Array], samples: np.ndarray) -> Any:
        """Return the target CDF of the KS test.

        ``per_batch``: the mixture of the per-batch curves, each batch
        weighted by its row count. Otherwise one curve: ``distribution_params``
        with ``user_provided``, the parameters of all the data with
        ``from_all_data``, else the parameters of the KS samples.
        """
        target = self._target()
        if self.mean_std_estimation == "per_batch":
            locs = batch_metrics[f"{col}_loc"].to_numpy()
            scales = batch_metrics[f"{col}_scale"].to_numpy()
            counts = batch_metrics[f"{col}_count"].to_numpy()
            weights = counts / counts.sum()

            def mixture(x: np.ndarray) -> np.ndarray:
                return np.asarray(
                    sum(w * target.cdf(x, loc, scale) for w, loc, scale in zip(weights, locs, scales, strict=True))
                )

            return mixture
        if self.mean_std_estimation == "from_all_data":
            all_loc, all_scale = self._all_data_loc_scale(col, batch_metrics)
            return lambda x: target.cdf(x, all_loc, all_scale)
        col_params = self.dist_params.get(col, {})
        if self.distribution == "normal":
            if self.mean_std_estimation == "user_provided":
                loc, scale = float(col_params["mean"]), float(col_params["std"])
            else:
                loc, scale = float(np.mean(samples)), float(np.std(samples, ddof=0))
            scale = scale if scale > 0.0 else self.epsilon
        else:
            low = float(col_params.get("min", np.min(samples)))
            high = float(col_params.get("max", np.max(samples)))
            loc, scale = low, high - low if high > low else self.epsilon
        return lambda x: target.cdf(x, loc, scale)

    def _compute_chi_square_metric(self, obs_counts: np.ndarray, exp_counts: np.ndarray) -> dict[str, Any]:
        """Compute chi-square goodness-of-fit test between observed and expected counts.

        Args:
            obs_counts: Observed frequency counts per bin.
            exp_counts: Expected frequency counts per bin.

        Returns:
            Dict with p_value, statistic, interpretation keys.
        """
        mask = exp_counts > 0
        if mask.sum() < 2:
            return {
                "p_value": float("nan"),
                "statistic": float("nan"),
                "interpretation": "insufficient_bins",
            }

        obs_sum = obs_counts[mask].sum()
        exp_sum = exp_counts[mask].sum()

        exp_counts_normalized = exp_counts[mask] * (obs_sum / exp_sum)
        try:
            chi = stats.chisquare(f_obs=obs_counts[mask], f_exp=exp_counts_normalized)
            return {
                "p_value": float(chi.pvalue),
                "statistic": float(chi.statistic),
                "interpretation": self.interpretation_thresholds.get(
                    "follows_distribution" if chi.pvalue >= self.alpha else "does_not_follow_distribution",
                    "follows_distribution",
                ),
            }
        except ValueError as e:
            return {
                "p_value": float("nan"),
                "statistic": float("nan"),
                "interpretation": f"chi_square_failed: {e!s}",
                "note": "using observed counts only due to statistical constraints",
            }

    def _compute_two_sample_chi_square_metric(self, ref_counts: np.ndarray, obs_counts: np.ndarray) -> dict[str, Any]:
        """Compute the chi-square homogeneity test between reference and observed counts.

        The reference is a sample too: the 2 x k contingency table of both count
        vectors is tested, on the bins where either count is positive, with k - 1
        degrees of freedom and no continuity correction.

        Args:
            ref_counts: Reference frequency counts per bin.
            obs_counts: Observed frequency counts per bin, on the same bins.

        Returns:
            Dict with p_value, statistic, interpretation keys.
        """
        mask = (ref_counts > 0) | (obs_counts > 0)
        if mask.sum() < 2 or ref_counts.sum() <= 0 or obs_counts.sum() <= 0:
            return {
                "p_value": float("nan"),
                "statistic": float("nan"),
                "interpretation": "insufficient_bins",
            }
        table = np.vstack([ref_counts[mask], obs_counts[mask]]).astype(np.float64)
        try:
            chi = stats.chi2_contingency(table, correction=False)
        except ValueError as e:
            return {
                "p_value": float("nan"),
                "statistic": float("nan"),
                "interpretation": f"chi_square_failed: {e!s}",
            }
        return {
            "p_value": float(chi.pvalue),
            "statistic": float(chi.statistic),
            "interpretation": self.interpretation_thresholds.get(
                "follows_distribution" if chi.pvalue >= self.alpha else "does_not_follow_distribution",
                "follows_distribution",
            ),
        }

    def _compute_ks_metric(self, col: str, batch_metrics: dict[str, pa.Array]) -> dict[str, Any]:
        """Compute Kolmogorov-Smirnov test using sampled data.

        Args:
            col: Column name.
            batch_metrics: Batch-level metrics dict containing KS samples.

        Returns:
            Dict with p_value, statistic, interpretation keys.
        """
        sample_key = f"{col}_ks_sample"
        if sample_key not in batch_metrics:
            return {
                "p_value": float("nan"),
                "statistic": float("nan"),
                "interpretation": "no_sample_data_found",
            }

        sample_arrays = batch_metrics[sample_key].to_numpy()
        ks_samples = sample_arrays if sample_arrays.ndim == 1 else sample_arrays.flatten()

        if len(ks_samples) == 0:
            return {
                "p_value": float("nan"),
                "statistic": float("nan"),
                "interpretation": "no_samples_available",
            }

        ks = stats.kstest(ks_samples, self._ks_reference_cdf(col, batch_metrics, ks_samples))

        return {
            "p_value": float(ks.pvalue),
            "statistic": float(ks.statistic),
            "interpretation": self.interpretation_thresholds.get(
                "follows_distribution" if ks.pvalue >= self.alpha else "does_not_follow_distribution",
                "follows_distribution",
            ),
            "sample_size": len(ks_samples),
            "note": "approximated_from_random_samples",
        }

    def _compute_shannon_entropy_metric(self, obs_counts: np.ndarray) -> dict[str, Any]:
        """Shannon entropy (natural log) of the observed counts per bin.

        Data spread evenly over k bins scores ln(k); data in one bin scores 0.

        Args:
            obs_counts: Observed counts per bin.

        Returns:
            Dict with entropy and interpretation.
        """
        h_obs = float(stats.entropy(obs_counts / obs_counts.sum()))
        is_high = h_obs > self.shannon_entropy_threshold
        return {
            "entropy": h_obs,
            "interpretation": self.interpretation_thresholds.get(
                "high_diversity" if is_high else "low_diversity",
                "high_diversity",
            ),
        }

    def _compute_grte_metric(self, obs_counts: np.ndarray, exp_counts: np.ndarray) -> dict[str, Any]:
        """Compute GRTE (exponential gap between observed and theoretical entropy).

        Args:
            obs_counts: Observed frequency counts per bin.
            exp_counts: Expected frequency counts per bin.

        Returns:
            Dict with grte_value and interpretation.
        """
        p_obs = obs_counts / obs_counts.sum()
        p_exp = exp_counts / exp_counts.sum()
        h_obs = float(stats.entropy(p_obs))
        h_exp = float(stats.entropy(p_exp))
        grte = float(np.exp(self.grte_scaling_factor * abs(h_exp - h_obs)))
        is_high = grte > self.grte_threshold
        return {
            "grte_value": grte,
            "interpretation": self.interpretation_thresholds.get(
                "high_representativeness" if is_high else "low_representativeness",
                "high_representativeness",
            ),
        }

    @staticmethod
    def _build_compute_metadata(
        total_samples: int,
        batch_metrics: dict[str, pa.Array],
        input_columns: list[str],
        distribution: str,
        metrics: list[str],
        bins: int,
    ) -> str:
        """Build metadata JSON string for compute results.

        Args:
            total_samples: Total number of values processed.
            batch_metrics: Batch-level metrics dict.
            input_columns: Input column names.
            distribution: Target distribution name.
            metrics: List of computed metric names.
            bins: Number of histogram bins.

        Returns:
            JSON-encoded metadata string.
        """
        return json.dumps(
            {
                "bins": bins,
                "distribution": distribution,
                "metrics_computed": metrics,
                "total_samples": total_samples,
                "columns_analyzed": [c for c in input_columns if f"{c}_count" in batch_metrics],
                "ks_sampling_enabled": "kolmogorov-smirnov" in metrics,
                "note": "KS test uses random sampling approximation for scalability",
            }
        )

    @staticmethod
    def _flatten_col_results(col_res: dict[str, Any], col: str, results: dict[str, Any]) -> None:
        """Flatten nested metric dicts into flat output keys.

        Args:
            col_res: Per-column metric results (potentially nested).
            col: Column name.
            results: Output dict to populate.
        """
        for key, value in col_res.items():
            if isinstance(value, dict):
                for prop, content in value.items():
                    results[f"{col}_{key}_{prop}"] = content
            else:
                results[f"{col}_{key}"] = value

    def _compute_column_results(
        self,
        col: str,
        batch_metrics: dict[str, pa.Array],
        results: dict[str, Any],
    ) -> int:
        """Compute all metrics for a single column and write them to results.

        Args:
            col: Column name.
            batch_metrics: Batch-level metrics dict.
            results: Output dict to populate (mutated in place).

        Returns:
            Number of values processed (0 if column has no valid data).
        """
        agg = self._aggregate_column_metrics(batch_metrics, col)
        if agg is None:
            return 0

        total_count, obs_counts, edges = agg
        exp_counts = self._compute_expected_counts(col, batch_metrics, total_count, edges)

        col_res: dict[str, Any] = {}

        if "chi-square" in self.metrics:
            col_res["chi-square"] = self._compute_chi_square_metric(obs_counts, exp_counts)

        if "kolmogorov-smirnov" in self.metrics:
            col_res["kolmogorov-smirnov"] = self._compute_ks_metric(col, batch_metrics)

        if "shannon-entropy" in self.metrics:
            col_res["shannon-entropy"] = self._compute_shannon_entropy_metric(obs_counts)

        if "grte" in self.metrics:
            col_res["grte"] = self._compute_grte_metric(obs_counts, exp_counts)

        if col_res:
            self._flatten_col_results(col_res, col, results)

        return total_count

    @override
    def compute(self, batch_metrics: dict[str, pa.Array] | None = None) -> dict[str, Any]:
        """Compute final dataset-level metrics by aggregating batch histograms.

        Args:
            batch_metrics: Dictionary of batch-level metrics collected during processing.

        Returns:
            Dictionary containing final scores and interpretations.
        """
        if not batch_metrics:
            return {"_metadata": {"error": "No batch metrics provided"}}
        if self.distribution == "custom":
            return self._compute_custom(batch_metrics)

        results: dict[str, Any] = {}
        total_samples = 0

        columns = self._columns()
        for col in columns:
            total_samples += self._compute_column_results(col, batch_metrics, results)

        results["_metadata"] = self._build_compute_metadata(
            total_samples,
            batch_metrics,
            columns,
            self.distribution,
            self.metrics,
            self.bins,
        )
        return results

    # custom mode: dataset-level computation

    @staticmethod
    def _sum_scalar(batch_metrics: dict[str, pa.Array], key: str) -> int:
        """Sum an int64 per-batch scalar metric (0 when absent)."""
        if key not in batch_metrics:
            return 0
        return int(np.sum(batch_metrics[key].to_numpy(zero_copy_only=False)))

    def _compute_custom_column(
        self,
        col: str,
        batch_metrics: dict[str, pa.Array],
        results: dict[str, Any],
        column_meta: dict[str, dict[str, int]],
    ) -> int:
        """Compute all metrics of one column against its reference histogram.

        Args:
            col: Column name.
            batch_metrics: Batch-level metrics dict.
            results: Output dict to populate (mutated in place).
            column_meta: Per-column metadata to populate (mutated in place).

        Returns:
            Number of values processed (0 if the column has no valid data).
        """
        agg = self._aggregate_column_metrics(batch_metrics, col)
        if agg is None:
            return 0
        total_count, obs_counts, _ = agg
        reference = self._reference_record(col)
        ref_counts = reference.counts.astype(np.float64)
        exp_counts = ref_counts * total_count / ref_counts.sum()
        column_meta[col] = {
            "bins": reference.bins,
            "reference_sample_count": reference.sample_count,
            "underflow": self._sum_scalar(batch_metrics, f"{col}_underflow"),
            "overflow": self._sum_scalar(batch_metrics, f"{col}_overflow"),
            "observed_in_empty_reference_bins": int(obs_counts[reference.counts == 0].sum()),
        }

        col_res: dict[str, Any] = {}
        if "chi-square" in self.metrics:
            col_res["chi-square"] = self._compute_two_sample_chi_square_metric(ref_counts, obs_counts)
        if "shannon-entropy" in self.metrics:
            col_res["shannon-entropy"] = self._compute_shannon_entropy_metric(obs_counts)
        if "grte" in self.metrics:
            col_res["grte"] = self._compute_grte_metric(obs_counts, exp_counts)
        self._flatten_col_results(col_res, col, results)
        return total_count

    def _warn_custom_anomalies(self, column_meta: dict[str, dict[str, int]]) -> None:
        """Log one warning per selection for clipped values and for mass in empty reference bins."""
        clipped = [
            f"'{col}' (underflow={meta['underflow']}, overflow={meta['overflow']})"
            for col, meta in column_meta.items()
            if meta["underflow"] or meta["overflow"]
        ]
        if clipped:
            logger.warning(
                f"[{self.name}] values outside the reference range were clipped into the edge bins: "
                f"{', '.join(clipped)}"
            )
        in_empty = [
            f"'{col}' ({meta['observed_in_empty_reference_bins']} values)"
            for col, meta in column_meta.items()
            if meta["observed_in_empty_reference_bins"]
        ]
        if in_empty:
            logger.warning(
                f"[{self.name}] observed values fall in bins where the reference has no value "
                f"(counted as a difference by chi-square): {', '.join(in_empty)}"
            )

    def _build_custom_metadata(self, total_samples: int, column_meta: dict[str, dict[str, int]]) -> str:
        """Build the metadata JSON string of a custom-reference computation."""
        reference = self._require_reference()
        bins = sorted({meta["bins"] for meta in column_meta.values()})
        return json.dumps(
            {
                "bins": bins[0] if len(bins) == 1 else bins,
                "distribution": "custom",
                "reference": {
                    "source": "configuration",
                    "sample_count": {col: record.sample_count for col, record in reference.items()},
                },
                "metrics_computed": self.metrics,
                "total_samples": total_samples,
                "columns_analyzed": list(column_meta),
                "columns": column_meta,
                "note": "expected counts are the reference counts rescaled to the observed total",
            }
        )

    def _compute_custom(self, batch_metrics: dict[str, pa.Array]) -> dict[str, Any]:
        """Compute dataset-level metrics against the reference histograms.

        Args:
            batch_metrics: Batch-level metrics collected during processing.

        Returns:
            Dictionary containing final scores, interpretations and ``_metadata``.
        """
        self._require_reference()
        results: dict[str, Any] = {}
        column_meta: dict[str, dict[str, int]] = {}
        total_samples = 0
        for col in self._columns():
            total_samples += self._compute_custom_column(col, batch_metrics, results, column_meta)
        self._warn_custom_anomalies(column_meta)
        results["_metadata"] = self._build_custom_metadata(total_samples, column_meta)
        return results

    @property
    def _rng(self) -> np.random.Generator:
        """The sampling generator, seeded with ``compute.seed`` (42 when unset)."""
        if self._rng_state is None:
            self._rng_state = np.random.default_rng(self.compute_seed if self.compute_seed is not None else 42)
        return self._rng_state

    @_rng.setter
    def _rng(self, generator: np.random.Generator) -> None:
        self._rng_state = generator

    @override
    def check_series_loader(self, loader: str, series: SeriesConfig) -> None:
        """Refuse the per-batch estimations on a series loader: how Series fall into batches would change results.

        Args:
            loader: Name of the series loader.
            series: Its ``series`` block.

        Raises:
            ValueError: With ``mean_std_estimation`` ``per_batch`` or ``from_first_batch``.
        """
        super().check_series_loader(loader, series)
        if self.mean_std_estimation in ("per_batch", "from_first_batch"):
            raise ValueError(
                f"[{self.name}] mean_std_estimation: {self.mean_std_estimation} on series loader '{loader}': a batch "
                "holds whole Series, so the estimate would depend on how Series fall into batches; use "
                "from_all_data (the default) or user_provided"
            )

    @override
    def reset(self) -> None:
        """Reset processor state for new processing run.

        In custom mode the reference and its bin edges are kept
        (they are startup state, not per-selection state); wildcard
        columns are resolved again on the next selection's first batch.
        """
        self._bin_edges = {}
        self._bin_params = {}
        self._initialized = False
        if self.distribution == "custom" and self._reference is not None:
            self._bin_edges = self._reference_edges()
            if not self._has_literal_columns():
                self._resolved_columns = None

    # utils methods for bin edge calculation

    def _bin_edges_normal(self, mean: float, std: float, bins: int) -> np.ndarray:
        """Calculate bin edges using the PPF of a Normal distribution.

        This ensures bins represent equal probability mass under the
        theoretical distribution. The first and last bins are extended
        to -inf and +inf respectively.
        """
        # logic from dqm-ml v1: use stats.norm.ppf with linspace(1/bins, 1, bins)
        bin_edges_list = [stats.norm.ppf(i / bins, mean, std) for i in range(1, bins)]
        return np.array([-np.inf] + bin_edges_list + [np.inf])

    def _bin_edges_uniform(self, param_min: float, param_max: float, bins: int, data: np.ndarray) -> np.ndarray:
        """Calculate linearly spaced bin edges for a Uniform distribution, plus an outer bin at each end.

        The range is determined by the minimum/maximum of both the configured
        parameters and the actual observed data. Values of later batches
        outside it fall into the outer bins (-inf to the first edge, last
        edge to +inf), so every value is counted.
        """
        low_edge = min(param_min, float(np.min(data)))
        high_edge = max(param_max, float(np.max(data)))
        # Handle degenerate case where all data is identical
        if high_edge <= low_edge:
            high_edge = low_edge + self.epsilon
        edges = np.linspace(low_edge, high_edge, bins + 1)
        # Bins are half-open [a, b): nudge the last finite edge so the maximum stays inside.
        edges[-1] = np.nextafter(high_edge, np.inf)
        return np.concatenate([[-np.inf], edges, [np.inf]])
