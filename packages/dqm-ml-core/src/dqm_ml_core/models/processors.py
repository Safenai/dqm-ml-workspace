"""Processor configuration models for DQM-ML pipelines.

Defines configuration classes for all supported processor types:
- Image feature extraction (luminosity, contrast, blur, entropy)
- Neural network embedding extraction
- Completeness metrics
- Representativeness evaluation (chi-square, GRTE, KS, Shannon entropy)
- Diversity metrics (Simpson, Gini, Shannon, richness)
- Domain gap measurement (MMD, discriminative, etc.)

Also includes supporting configuration for models, inference, kernels,
distance metrics, and summary statistics.
"""

from difflib import get_close_matches
import itertools
import math
from typing import Annotated, Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from dqm_ml_core.models.columns import ColumnsConfig
from dqm_ml_core.utils.matching import has_pattern

_LUMINOSITY_STANDARDS: dict[str, tuple[float, float, float]] = {
    "bt601": (0.299, 0.587, 0.114),
    "bt709": (0.2126, 0.7152, 0.0722),
    "bt2020": (0.2627, 0.6780, 0.0593),
}
BT709_WEIGHTS = _LUMINOSITY_STANDARDS["bt709"]


class _ProcessorBase(BaseModel):
    """Base processor configuration with common fields.

    Attributes:
        name: Unique processor name.
        type: Processor type discriminator for serialization.
        columns: Column input/output configuration.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="Unique processor name.")
    type: str = Field(description="Processor type discriminator.")
    columns: ColumnsConfig | None = None

    names_outputs_after_inputs: ClassVar[bool] = False
    """True when the outputs are named ``{input column}_{feature}``: only then do ``prefix`` / ``suffix`` apply."""

    @model_validator(mode="after")
    def _affixes_where_applied(self) -> "_ProcessorBase":
        """Reject ``columns.prefix`` / ``suffix`` on a processor whose output names do not use them."""
        if self.names_outputs_after_inputs or self.columns is None:
            return self
        for affix in ("prefix", "suffix"):
            if getattr(self.columns, affix):
                raise ValueError(
                    f"[{self.name}] columns.{affix} is only applied by image_features, image_embedding, angle and "
                    f"series_features; "
                    f"'{self.type}' does not name its outputs after its input columns: remove it"
                )
        return self

    def _require_input(self) -> None:
        """Raise when ``columns.input`` is missing or empty: the processor does not guess its columns."""
        if self.columns is None or not self.columns.input:
            raise ValueError(f"[{self.name}] columns.input is required: list the column(s) holding the images")


class HistogramConfig(BaseModel):
    """Histogram parameters for feature extraction.

    Attributes:
        bins: Number of histogram bins (must be positive).
    """

    model_config = ConfigDict(extra="forbid")

    bins: int = Field(default=256, gt=0, description="Number of histogram bins.")


class ImageFeaturesProcessorConfig(_ProcessorBase):
    """Configuration for low-level image feature extraction.

    Extracts luminosity, contrast, blur, and entropy features from images.

    Attributes:
        type: Processor type discriminator ("image_features").
        features: List of image features to compute.
        batch_size: Batch size for image processing.
        grayscale: Kept for compatibility; images are always converted to grayscale
            with ``luminosity_weights``.
        normalize: Whether to scale gray levels to [0, 1] as gray / 255 (blur on [0, 1]
            rather than 0-255).
        laplacian_kernel: Laplacian kernel size for blur detection ("3x3" or "5x5").
        clip_percentiles: Percentile clipping for extreme pixel values, e.g. (1, 99),
            without rescaling.
        histogram: Histogram configuration for feature computation.
        luminosity_weights: Luminosity weights for grayscale conversion.
            Standard name ('bt601', 'bt709', 'bt2020') or [R, G, B] list/tuple.
            Defaults to BT.709 when None; applied to every RGB image.
    """

    type: Literal["image_features"] = "image_features"
    names_outputs_after_inputs: ClassVar[bool] = True

    @model_validator(mode="after")
    def _input_required(self) -> "ImageFeaturesProcessorConfig":
        """The columns holding the images are named, never guessed."""
        self._require_input()
        return self

    features: list[Literal["luminosity", "contrast", "blur", "entropy"]] = Field(
        default=["luminosity", "contrast", "blur", "entropy"],
        min_length=1,
        description="Image features to compute and write.",
    )
    batch_size: int = Field(
        default=64,
        gt=0,
        description="Images decoded at once inside a loader batch (memory only; results unchanged).",
    )
    grayscale: bool = Field(
        default=True,
        description="Kept for compatibility: images are always converted to grayscale with luminosity_weights.",
    )
    normalize: bool = Field(
        default=True,
        description="Scale gray levels to [0, 1] as gray / 255, the same scale for every image. "
        "Luminosity, contrast and entropy (up to 256 histogram bins) do not depend on it; "
        "blur is on [0, 1] with true, on 0-255 with false (65,025 times larger).",
    )
    laplacian_kernel: Literal["3x3", "5x5"] = Field(
        default="3x3", description="Laplacian kernel size for blur detection."
    )
    clip_percentiles: tuple[int, int] | None = Field(
        default=None,
        description="Clip each image to these percentiles of its own gray levels, e.g. (1, 99), without rescaling.",
    )
    histogram: HistogramConfig | None = None
    luminosity_weights: str | tuple[float, float, float] | None = Field(
        default=None,
        description="Luminosity weights for grayscale conversion. "
        "Standard name ('bt601', 'bt709', 'bt2020') or [R, G, B] list. "
        "Defaults to BT.709 when None; applied to every RGB image.",
    )

    @field_validator("luminosity_weights", mode="before")
    @classmethod
    def _normalize_luminosity_weights(cls, v: Any) -> Any:
        """Normalize luminosity weights input to standard key or tuple.

        Args:
            v: Input value - None, standard name string, or [R, G, B] list/tuple.

        Returns:
            Normalized value: None, standard key (e.g. "bt709"), or tuple of 3 floats.

        Raises:
            ValueError: If input is not a recognized standard, list/tuple of length 3, or None.
        """
        if v is None:
            return v
        if isinstance(v, str):
            key = v.lower().replace(".", "")
            if key not in _LUMINOSITY_STANDARDS:
                raise ValueError(f"Unknown luminosity standard '{v}'. Use one of {list(_LUMINOSITY_STANDARDS)}.")
            return key
        if isinstance(v, (list, tuple)):
            if len(v) != 3:
                raise ValueError(f"luminosity_weights must have exactly 3 elements, got {len(v)}.")
            return tuple(v)
        raise ValueError(f"luminosity_weights must be a standard name, [R,G,B] list, or None, got {type(v).__name__}.")


class ModelConfig(BaseModel):
    """Neural network model configuration for embedding extraction.

    Attributes:
        arch: Model architecture name (e.g., "resnet18", "resnet50").
        n_layer_feature: Layer index (negative for reverse) or list of layer names
            for feature extraction. Default -2 (second to last layer).
        device: Device for model inference ("auto", "cpu", "cuda").
    """

    model_config = ConfigDict(extra="forbid")

    arch: str = Field(default="resnet18", description="Model architecture name.")
    n_layer_feature: int | list[str] = Field(
        default=-2,
        description="Layer index or list of layer names for feature extraction.",
    )
    device: Literal["auto", "cpu", "cuda"] = Field(
        default="auto",
        description="Device for model inference.",
    )


class InferConfig(BaseModel):
    """Inference pre-processing settings for image embeddings.

    Attributes:
        batch_size: Inference batch size.
        width: Resize width for input images.
        height: Resize height for input images.
        norm_mean: Per-channel mean used for normalization (ImageNet defaults).
        norm_std: Per-channel std used for normalization (ImageNet defaults).
    """

    model_config = ConfigDict(extra="forbid")

    batch_size: int = Field(default=32, gt=0, description="Inference batch size.")
    width: int = Field(default=224, gt=0, description="Resize width for input images.")
    height: int = Field(default=224, gt=0, description="Resize height for input images.")
    norm_mean: list[float] = Field(
        default=[0.485, 0.456, 0.406],
        description="Per-channel mean used for normalization.",
    )
    norm_std: list[float] = Field(
        default=[0.229, 0.224, 0.225],
        description="Per-channel std used for normalization.",
    )


class FeaturesEmbeddingsProcessorConfig(_ProcessorBase):
    """Configuration for neural-network embedding feature extraction.

    Extracts deep learning embeddings from images using a configured model.

    Attributes:
        type: Processor type discriminator ("image_embedding"; "features_embeddings",
            its former name, is a deprecated alias removed in the next release).
        model: Neural network model configuration.
        infer: Inference pre-processing settings.
    """

    type: Literal["image_embedding", "features_embeddings"] = Field(
        default="image_embedding",
        description=(
            "Processor type: image_embedding. features_embeddings is its deprecated former name, "
            "still accepted with a warning and removed in the next release."
        ),
    )
    names_outputs_after_inputs: ClassVar[bool] = True

    @model_validator(mode="after")
    def _input_required(self) -> "FeaturesEmbeddingsProcessorConfig":
        """The columns holding the images are named, never guessed."""
        self._require_input()
        return self

    model: ModelConfig = Field(default_factory=ModelConfig)
    infer: InferConfig = Field(default_factory=InferConfig)
    # luminosity_weights: TODO


class CompletenessProcessorConfig(_ProcessorBase):
    """Configuration for completeness metric computation.

    Computes per-column and overall completeness (non-null) metrics.

    Attributes:
        type: Processor type discriminator ("completeness").
        include_per_column: Include per-column completeness scores in output.
        include_overall: Include overall completeness score in output.
        include_metadata: Include metadata (total rows, null counts) in output.
    """

    type: Literal["completeness"] = "completeness"
    include_per_column: bool = Field(default=True, description="Include per-column completeness scores.")
    include_overall: bool = Field(default=True, description="Include overall completeness score.")
    include_metadata: bool = Field(default=False, description="Include metadata in output.")


class InterpretationConfig(BaseModel):
    """Human-readable labels for representativeness and diversity results.

    A label left unset keeps its identifier (the field name).

    Attributes:
        follows_distribution: Label when data follows the expected distribution.
        does_not_follow_distribution: Label when data diverges from expected distribution.
        high_diversity: Label for high diversity results.
        low_diversity: Label for low diversity results.
        high_representativeness: Label for high representativeness results.
        low_representativeness: Label for low representativeness results.
    """

    model_config = ConfigDict(extra="forbid")

    follows_distribution: str = Field(
        default="follows_distribution",
        description="Label when data follows the distribution.",
    )
    does_not_follow_distribution: str = Field(
        default="does_not_follow_distribution", description="Label when data diverges."
    )
    high_diversity: str = Field(default="high_diversity", description="Label for high diversity.")
    low_diversity: str = Field(default="low_diversity", description="Label for low diversity.")
    high_representativeness: str = Field(
        default="high_representativeness",
        description="Label for high representativeness.",
    )
    low_representativeness: str = Field(
        default="low_representativeness",
        description="Label for low representativeness.",
    )


class HistogramsConfig(BaseModel):
    """Histogram parameters for representativeness evaluation.

    Attributes:
        bins: Number of histogram bins (must be positive).
    """

    model_config = ConfigDict(extra="forbid")

    bins: int = Field(default=10, gt=0, description="Number of histogram bins.")


class ShannonConfig(BaseModel):
    """Shannon-entropy threshold configuration for representativeness.

    Attributes:
        threshold: Entropy of the observed counts above which a column is labelled high diversity.
    """

    model_config = ConfigDict(extra="forbid")

    threshold: float = Field(
        default=2.0,
        description="Entropy (natural log) of the observed counts above which the label is 'high_diversity'; "
        "the entropy is at most ln(bins), 2.30 for 10 bins.",
    )


class GrteConfig(BaseModel):
    """Gini-ratio-threshold-entropy (GRTE) configuration for representativeness.

    Attributes:
        threshold: Gini ratio threshold for flagging.
        scaling_factor: Scaling applied to the Gini ratio (negative inverts).
    """

    model_config = ConfigDict(extra="forbid")

    threshold: float = Field(default=0.5, description="Gini ratio threshold.")
    scaling_factor: float = Field(default=-2.0, description="Scaling applied to the Gini ratio.")


class KsConfig(BaseModel):
    """Kolmogorov-Smirnov test configuration for representativeness.

    Attributes:
        sample_size: Most values drawn per batch for the KS test.
        min_sample_size: Fewest values drawn per batch for the KS test.
        sample_divisor: Divisor for automatic sample-size calculation.
    """

    model_config = ConfigDict(extra="forbid")

    sample_size: int = Field(default=500, gt=0, description="Most values drawn per batch for the KS test.")
    min_sample_size: int = Field(default=50, gt=0, description="Fewest values drawn per batch for the KS test.")
    sample_divisor: int = Field(
        default=20,
        gt=0,
        description="Divisor for automatic sample-size calculation.",
    )


class ColumnDistributionParams(BaseModel):
    """Per-column parameters of the representativeness target: mean and std (normal) or min and max (uniform)."""

    column: str
    mean: float | None = None
    std: float | None = None
    min: float | None = None
    max: float | None = None


class ReferenceHistogramConfig(BaseModel):
    """One reference histogram of ``distribution: custom``, copied from a ``distribution`` processor output.

    Attributes:
        column: Input column the histogram describes.
        edges: Bin edges, copied from ``{column}_hist_edges``.
        counts: Bin counts, copied from ``{column}_hist_counts``.
    """

    model_config = ConfigDict(extra="forbid")

    column: str = Field(min_length=1, description="Input column the histogram describes.")
    edges: list[Annotated[float, Field(allow_inf_nan=False)]] = Field(
        min_length=2,
        description="Bin edges, increasing; copied from the distribution output ({column}_hist_edges).",
    )
    counts: list[Annotated[int, Field(ge=0)]] = Field(
        description="Bin counts, one fewer than the edges; copied from the distribution output ({column}_hist_counts).",
    )


_CUSTOM_CONFLICTS = ("histogram", "distribution_params", "expected_counts_method", "ks")
"""Representativeness options that have no meaning with ``distribution: custom``."""

_RepresentativenessMetric = Literal["chi-square", "grte", "kolmogorov-smirnov", "shannon-entropy"]
_CUSTOM_DEFAULT_METRICS: list[_RepresentativenessMetric] = ["chi-square", "grte", "shannon-entropy"]
"""Default ``metrics`` with ``distribution: custom`` (KS needs the reference's values)."""


class RepresentativenessProcessorConfig(_ProcessorBase):
    """Configuration for representativeness evaluation against a reference distribution.

    Evaluates how well a dataset represents a target distribution using
    multiple statistical metrics.

    Attributes:
        type: Processor type discriminator ("representativeness").
        metrics: List of representativeness metrics to compute.
        alpha: Significance level for statistical tests.
        epsilon: Small constant to avoid division by zero.
        distribution: Expected reference distribution ("normal", "uniform", or
            "custom" for reference histograms copied from a ``distribution``
            processor output).
        interpretation: Human-readable labels for results.
        histogram: Histogram configuration for evaluation.
        shannon: Shannon entropy threshold configuration.
        grte: GRTE configuration.
        ks: Kolmogorov-Smirnov test configuration.
    """

    type: Literal["representativeness"] = "representativeness"
    metrics: list[_RepresentativenessMetric] = Field(
        default=["chi-square", "grte", "kolmogorov-smirnov", "shannon-entropy"],
        description=(
            "Representativeness metrics to compute: chi-square, grte, kolmogorov-smirnov, shannon-entropy "
            "(default: all four; with custom, chi-square, grte and shannon-entropy)."
        ),
    )
    alpha: float = Field(default=0.05, description="Significance level for statistical tests.")
    epsilon: float = Field(
        default=1e-9,
        gt=0,
        description="Small constant to avoid division by zero.",
    )
    distribution: Literal["normal", "uniform", "custom"] = Field(
        default="normal",
        description=(
            "Expected reference distribution: normal, uniform, or custom (reference histograms "
            "copied from the output of a 'distribution' processor)."
        ),
    )
    expected_counts_method: Literal["cdf", "monte_carlo"] = Field(
        default="cdf",
        description=(
            "Method for computing expected bin counts. "
            "'cdf' — exact expected counts via CDF (deterministic). "
            "'monte_carlo' — Monte Carlo sampling via RNG (stochastic)."
        ),
    )
    distribution_params: list[ColumnDistributionParams] | None = Field(
        default=None,
        description=(
            "Per-column parameters of the target, mean and std (normal) or min and max (uniform), "
            "one row per analyzed column; the bins and expected counts come from them. Omitted: "
            "estimated from all the data (bins from the first batch). Required on a series loader. "
            "Example: [{'column': 'col1', 'mean': 0.0, 'std': 1.0}]"
        ),
    )
    interpretation: InterpretationConfig | None = None
    histogram: HistogramsConfig | None = None
    shannon: ShannonConfig | None = None
    grte: GrteConfig | None = None
    ks: KsConfig | None = None
    reference: list[ReferenceHistogramConfig] | None = Field(
        default=None,
        description=(
            "Reference histograms of distribution: custom, one per input column, as "
            "[{column, edges, counts}] copied from the output of a 'distribution' processor. "
            "Required with custom, not allowed otherwise."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _reject_removed_estimation(cls, data: Any) -> Any:
        """Explain the removed ``mean_std_estimation`` key instead of a generic "extra forbidden" error."""
        if not isinstance(data, dict) or "mean_std_estimation" not in data:
            return data
        mode = data["mean_std_estimation"]
        what_to_write = {
            "user_provided": "keep distribution_params and remove the key",
            "from_all_data": "remove the key (estimating from all the data is the default)",
            "from_first_batch": (
                "this mode was removed: the first batch's sampling error was read as a mismatch of the "
                "whole dataset; remove the key to estimate from all the data, or give distribution_params"
            ),
            "per_batch": (
                "this mode was removed: each batch fitted on its own parameters missed a drift of the mean; "
                "remove the key to estimate from all the data, or give distribution_params"
            ),
        }.get(
            mode,
            "remove the key: the parameters come from distribution_params when given, else from all the data",
        )
        raise ValueError(
            f"[{data.get('name', 'representativeness')}] 'mean_std_estimation' was removed "
            f"(got {mode!r}): {what_to_write}"
        )

    @model_validator(mode="after")
    def _validate_custom(self) -> "RepresentativenessProcessorConfig":
        """Check the options against the ``distribution``; set the default ``metrics`` of ``custom``.

        A conflicting option counts as set when it was given with a value
        other than its default (an explicit default has no effect and is
        indistinguishable from an unset field once the job re-validates
        the dumped config).
        """
        if self.distribution != "custom":
            if self.reference is not None:
                raise ValueError(
                    f"[{self.name}] 'reference' is only allowed with distribution: custom "
                    f"(got distribution: {self.distribution})"
                )
            return self
        if not self.reference:
            raise ValueError(
                f"[{self.name}] distribution: custom requires 'reference', the histograms to compare "
                "against: [{column, edges, counts}], copied from the output of a 'distribution' processor"
            )
        self._check_reference_columns(self.reference)
        conflicts = [
            name
            for name in _CUSTOM_CONFLICTS
            if name in self.model_fields_set and getattr(self, name) != type(self).model_fields[name].default
        ]
        if conflicts:
            raise ValueError(
                f"[{self.name}] distribution: custom takes its bins and expected counts from "
                f"'reference'; remove {conflicts}"
            )
        if "metrics" not in self.model_fields_set:
            self.metrics = list(_CUSTOM_DEFAULT_METRICS)
        elif "kolmogorov-smirnov" in self.metrics:
            raise ValueError(
                f"[{self.name}] 'kolmogorov-smirnov' cannot be computed with distribution: custom: "
                "KS compares the values themselves, so it needs the values of the reference, which a "
                "custom distribution does not hold. Use chi-square, grte or shannon-entropy, or a "
                "normal / uniform reference."
            )
        return self

    def _check_histogram(self, entry: ReferenceHistogramConfig) -> None:
        """Check the lengths, the increasing edges and the positive total of one reference histogram."""
        if len(entry.edges) != len(entry.counts) + 1:
            raise ValueError(
                f"[{self.name}] reference of '{entry.column}': edges must have one value more than counts "
                f"(got {len(entry.edges)} edges and {len(entry.counts)} counts)"
            )
        for low, high in zip(entry.edges, entry.edges[1:], strict=False):
            if high <= low:
                raise ValueError(
                    f"[{self.name}] reference of '{entry.column}': edges must be strictly increasing "
                    f"(got {low} then {high})"
                )
        if sum(entry.counts) == 0:
            raise ValueError(f"[{self.name}] the reference histogram of '{entry.column}' is empty (all counts are 0)")

    def _check_reference_columns(self, reference: list[ReferenceHistogramConfig]) -> None:
        """Check each histogram and reject duplicate columns; with literal inputs, match inputs and reference.

        Wildcard or excluded inputs are matched on the first batch, by the processor.
        """
        for entry in reference:
            self._check_histogram(entry)
        names = [r.column for r in reference]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"[{self.name}] 'reference' lists column(s) {duplicates} more than once")
        columns = self.columns
        if columns is None or not columns.input or columns.exclude or any(has_pattern(c) for c in columns.input):
            return
        inputs = columns.input
        missing = [c for c in inputs if c not in names]
        if missing:
            hints = [
                f"'{c}' (closest: '{m[0]}')" if (m := get_close_matches(c, names, n=1)) else f"'{c}'" for c in missing
            ]
            raise ValueError(
                f"[{self.name}] input column(s) {', '.join(hints)} have no entry in 'reference' "
                f"(reference columns: {names})"
            )
        extra = [n for n in names if n not in inputs]
        if extra:
            raise ValueError(
                f"[{self.name}] 'reference' has entries for column(s) {extra} that are not compared "
                f"(columns.input: {inputs}): remove them or add them to the inputs"
            )


class DiversityProcessorConfig(_ProcessorBase):
    """Configuration for diversity metric computation.

    Computes diversity metrics: Simpson, Gini, Shannon entropy, and richness.

    Attributes:
        type: Processor type discriminator ("diversity").
        metrics: List of diversity metrics to compute.
    """

    type: Literal["diversity"] = "diversity"
    metrics: list[Literal["simpson", "gini", "shannon", "richness"]] = Field(
        default=["simpson", "gini", "shannon", "richness"],
        description="Diversity metrics to compute: simpson, gini, shannon, richness.",
    )


class KernelParamsRbf(BaseModel):
    """RBF (Radial Basis Function) kernel parameters for distance metrics.

    Attributes:
        gamma: RBF kernel gamma parameter (inverse kernel width).
    """

    model_config = ConfigDict(extra="forbid")

    gamma: float = Field(default=1.0, description="RBF kernel gamma parameter.")


class KernelParamsPoly(BaseModel):
    """Polynomial kernel parameters for distance metrics.

    Attributes:
        degree: Polynomial degree.
        gamma: Polynomial kernel gamma parameter.
        coefficient0: Polynomial kernel coefficient offset (constant term).
    """

    model_config = ConfigDict(extra="forbid")

    degree: float = Field(default=3.0, description="Polynomial degree.")
    gamma: float = Field(default=1.0, description="Polynomial kernel gamma.")
    coefficient0: float = Field(default=1.0, description="Polynomial kernel coefficient offset.")


class DistanceConfig(BaseModel):
    """Distance metric configuration for domain-gap computation.

    Attributes:
        metric: Distance metric name (e.g., "mmd_linear", "fid", "pad").
        evaluator: Error metric of the ``pad`` classifier (``mse`` or ``mae``).
        k: Number of nearest neighbors (for k-NN based metrics).
        feature_weights: Per-feature weights for weighted distance computation.
        kernel_params: Kernel parameters (RBF or Polynomial) for kernel-based metrics.
        epsilon: Regularization epsilon for numerical stability of covariance-based metrics.
        klmvn_var_eps: Variance regularization for KL divergence numerical stability.
    """

    model_config = ConfigDict(extra="forbid")

    metric: Literal["mmd_linear", "mmd_rbf", "mmd_poly", "cmd", "wasserstein_1d", "pad", "fid", "klmvn_diag"] = Field(
        description="Distance metric: mmd_linear, mmd_rbf, mmd_poly, cmd, wasserstein_1d, pad, fid or klmvn_diag."
    )
    evaluator: Literal["mse", "mae"] | None = Field(
        default=None, description="Error of the pad classifier: mse (default) or mae."
    )

    @field_validator("metric", "evaluator", mode="before")
    @classmethod
    def _lowercase(cls, value: Any) -> Any:
        """Metric and evaluator names are case-insensitive."""
        return value.lower() if isinstance(value, str) else value

    k: int | None = Field(
        default=None,
        description="Number of nearest neighbors (if applicable).",
    )
    feature_weights: list[float] | None = Field(
        default=None,
        description="Per-feature weights for weighted distance computation.",
    )
    kernel_params: KernelParamsRbf | KernelParamsPoly | None = None
    epsilon: float = Field(
        default=1e-6,
        ge=0,
        description="Regularization epsilon for numerical stability of covariance-based metrics (e.g. FID).",
    )
    klmvn_var_eps: float = Field(
        default=0.0,
        ge=0,
        description=(
            "Variance regularization for klmvn_diag numerical stability "
            "(default 0.0). When > 0, source and target variances are "
            "replaced by var + klmvn_var_eps * mean(var) before computing "
            "KL divergence, preventing blow-up from near-zero variance "
            "dimensions."
        ),
    )


class HistogramSummaryConfig(BaseModel):
    """Histogram settings for embedding summary statistics.

    Attributes:
        dims: Number of dimensions to histogram.
        bins: Number of bins per dimension (must be positive).
        range: Histogram range [min, max] per dimension; the default
            (-3, 3) targets roughly normalized embeddings — set it to
            the embeddings' scale, as out-of-range values are clipped.
    """

    model_config = ConfigDict(extra="forbid")

    dims: int = Field(default=64, gt=0, description="Number of dimensions to histogram.")
    bins: int = Field(default=32, gt=0, description="Number of bins per dimension.")
    range: list[float] = Field(
        default=[-3.0, 3.0],
        description=(
            "Histogram range [min, max]; the default (-3, 3) targets roughly "
            "normalized embeddings — set it to your embeddings' scale."
        ),
    )


class SummaryConfig(BaseModel):
    """Embedding summary configuration for domain-gap computation.

    Attributes:
        collect_sum_outer: Collect sum-of-outer-products for covariance estimation.
        store_embeddings: Store full embedding vectors in output.
        histogram: Histogram configuration for embedding summaries.
    """

    model_config = ConfigDict(extra="forbid")

    collect_sum_outer: bool | None = Field(
        default=None,
        description="Collect sum-of-outer-products for covariance estimation.",
    )
    store_embeddings: bool | None = Field(default=None, description="Store full embedding vectors.")
    histogram: HistogramSummaryConfig | None = None


class DomainGapProcessorConfig(_ProcessorBase):
    """Configuration for domain-gap (distribution shift) measurement.

    Measures distribution shift between selections from embeddings —
    numerical vectors produced by a features processor (e.g.
    ``image_embedding``) or read from the data — using a configured
    distance metric.

    Attributes:
        type: Processor type discriminator ("domain_gap").
        columns: Column input configuration (required).
        distance: Distance metric configuration.
        summary: Embedding summary configuration.
    """

    type: Literal["domain_gap"] = "domain_gap"
    columns: ColumnsConfig = Field(description="Column input configuration (required).")
    distance: DistanceConfig = Field(description="Distance metric configuration.")
    summary: SummaryConfig | None = None

    @model_validator(mode="after")
    def _validate_domain_gap(self) -> "DomainGapProcessorConfig":
        """Validate domain-gap configuration constraints."""
        if self.columns and not self.columns.input:
            raise ValueError("'columns.input' is required and must not be empty for domain_gap processors")
        inputs = self.columns.input
        metric = self.distance.metric
        self._check_summary(metric)
        if metric != "cmd" and len(inputs) > 1:
            raise ValueError(
                f"[{self.name}] domain_gap '{metric}' compares one embedding column, got {inputs}: "
                "use one domain_gap processor per embedding"
            )
        patterns = [c for c in inputs if has_pattern(c)]
        if self.distance.feature_weights is not None and patterns:
            raise ValueError(
                f"[{self.name}] distance.feature_weights cannot weight the pattern(s) {patterns}: "
                "list the columns explicitly to weight them"
            )
        if self.distance and self.distance.feature_weights is not None and self.columns and self.columns.input:
            n_cols = len(self.columns.input)
            if len(self.distance.feature_weights) != n_cols:
                raise ValueError(
                    f"feature_weights length ({len(self.distance.feature_weights)}) "
                    f"must match columns.input length ({n_cols})"
                )
        return self

    def _check_summary(self, metric: str) -> None:
        """Reject summary settings that leave the metric without the statistics it reads."""
        summary = self.summary
        if summary is None:
            return
        if summary.store_embeddings is False and metric in ("mmd_rbf", "mmd_poly", "pad"):
            raise ValueError(
                f"[{self.name}] domain_gap '{metric}' reads the stored embeddings: "
                "remove summary.store_embeddings: false"
            )
        if summary.collect_sum_outer is False and metric == "fid":
            raise ValueError(
                f"[{self.name}] domain_gap 'fid' reads the covariance: remove summary.collect_sum_outer: false"
            )
        if summary.histogram is not None and metric != "wasserstein_1d":
            raise ValueError(
                f"[{self.name}] summary.histogram is only read by the wasserstein_1d metric, "
                f"not by '{metric}': remove it"
            )


class ColumnRange(BaseModel):
    """Bins of one column for the distribution histogram: a range or explicit edges.

    Attributes:
        column: Column name (must be one of ``columns.input``).
        min: Lower edge of the first bin; with ``max``, the range is cut into
            ``bins`` (or ``histogram.bins``) equal-width bins.
        max: Upper edge of the last bin (must be greater than ``min``).
        bins: Number of equal-width bins of this column's range; overrides
            ``histogram.bins`` for this column (not with ``edges``).
        edges: Explicit bin edges, finite and strictly increasing (at least
            2 values, so at least one bin); replaces ``min``, ``max`` and ``bins``.
    """

    model_config = ConfigDict(extra="forbid")

    column: str = Field(description="Column name (one of columns.input).")
    min: float | None = Field(
        default=None, description="Lower edge of the first bin (with max and histogram.bins; not with edges)."
    )
    max: float | None = Field(
        default=None, description="Upper edge of the last bin (must be greater than min; not with edges)."
    )
    bins: int | None = Field(
        default=None,
        gt=0,
        description="Number of equal-width bins of this column's range (overrides histogram.bins; not with edges).",
    )
    edges: list[float] | None = Field(
        default=None,
        description="Explicit bin edges, finite and strictly increasing, at least 2 values (instead of min and max).",
    )

    @model_validator(mode="after")
    def _validate_range(self) -> "ColumnRange":
        """Require either finite ``min < max`` (optional ``bins``) or finite, strictly increasing ``edges``."""
        has_bounds = self.min is not None or self.max is not None
        if self.edges is not None:
            if has_bounds:
                raise ValueError(
                    f"histogram.ranges: column '{self.column}' gives both 'edges' and 'min'/'max': keep one"
                )
            if self.bins is not None:
                raise ValueError(
                    f"histogram.ranges: column '{self.column}' gives both 'edges' and 'bins': "
                    "the edges already fix the bins, remove 'bins'"
                )
            return self._validate_edges(self.edges)
        if self.min is None or self.max is None:
            raise ValueError(f"histogram.ranges: column '{self.column}' needs 'min' and 'max', or 'edges'")
        if not (math.isfinite(self.min) and math.isfinite(self.max)):
            raise ValueError(f"histogram.ranges: column '{self.column}' needs finite 'min' and 'max'")
        if self.min >= self.max:
            raise ValueError(
                f"histogram.ranges: column '{self.column}' needs min < max (got min={self.min}, max={self.max})"
            )
        return self

    def _validate_edges(self, edges: list[float]) -> "ColumnRange":
        """Require at least 2 finite, strictly increasing edges."""
        if len(edges) < 2:
            raise ValueError(
                f"histogram.ranges: column '{self.column}' needs at least 2 edges (one bin), got {len(edges)}"
            )
        if not all(math.isfinite(e) for e in edges):
            raise ValueError(f"histogram.ranges: column '{self.column}' needs finite 'edges'")
        if any(b <= a for a, b in itertools.pairwise(edges)):
            raise ValueError(
                f"histogram.ranges: column '{self.column}' needs strictly increasing 'edges' (got {edges})"
            )
        return self


class DistributionHistogramConfig(BaseModel):
    """Histogram parameters of the distribution processor.

    Attributes:
        bins: Default number of equal-width bins of the columns given with ``min``
            and ``max``; required when one of them has no ``bins`` of its own,
            refused when no column reads it.
        ranges: One entry per input column: ``{column, min, max}`` (optional
            ``bins``) or ``{column, edges}``.
    """

    model_config = ConfigDict(extra="forbid")

    bins: int | None = Field(
        default=None,
        gt=0,
        description="Default number of equal-width bins of the columns given with min and max but without bins.",
    )
    ranges: list[ColumnRange] = Field(
        min_length=1,
        description=(
            "Bins per input column: a list of {column, min, max} (optional bins) or {column, edges}; "
            "columns must equal columns.input."
        ),
    )

    @model_validator(mode="after")
    def _validate_unique_columns(self) -> "DistributionHistogramConfig":
        """Reject a column declared twice, and ``bins`` missing or unused."""
        columns = self.range_columns()
        duplicates = sorted({c for c in columns if columns.count(c) > 1})
        if duplicates:
            raise ValueError(f"histogram.ranges: duplicate column(s) {duplicates}")
        default_bins = [r.column for r in self.ranges if r.edges is None and r.bins is None]
        if default_bins and self.bins is None:
            raise ValueError(
                f"histogram.bins is required: column(s) {default_bins} give 'min' and 'max' without their own 'bins'"
            )
        if not default_bins and self.bins is not None:
            raise ValueError(
                "histogram.bins is only read for columns given with 'min' and 'max' without their own 'bins'; "
                f"every column gives 'edges' or its own 'bins' ({self.range_columns()}): remove it"
            )
        return self

    def range_columns(self) -> list[str]:
        """Return the declared columns, in declaration order."""
        return [r.column for r in self.ranges]

    def column_edges(self) -> dict[str, list[float]]:
        """Return the bin edges of each declared column: its ``edges``, or equal-width bins of its range.

        The number of equal-width bins is the column's own ``bins``, else ``histogram.bins``.

        Equal-width edges are computed as ``numpy.linspace`` does (``min + i * step``, last edge exactly ``max``).
        """
        edges: dict[str, list[float]] = {}
        for r in self.ranges:
            if r.edges is not None:
                edges[r.column] = list(r.edges)
            elif r.min is not None and r.max is not None:
                bins = r.bins if r.bins is not None else self.bins
                if bins is not None:
                    step = (r.max - r.min) / bins
                    edges[r.column] = [r.min + i * step for i in range(bins)] + [r.max]
        return edges


def check_range_columns(columns: list[str], range_columns: list[str]) -> None:
    """Check that the declared range columns equal the input columns.

    Args:
        columns: Resolved input column names.
        range_columns: Columns declared in ``histogram.ranges``.

    Raises:
        ValueError: Listing missing and extra columns on both sides.
    """
    missing = [c for c in columns if c not in range_columns]
    extra = [c for c in range_columns if c not in columns]
    if missing or extra:
        raise ValueError(
            "histogram.ranges must declare exactly the input columns: "
            f"input columns without a range: {missing}; ranges for columns not in input: {extra} "
            f"(columns.input: {columns}; histogram.ranges columns: {range_columns})"
        )


class DistributionProcessorConfig(_ProcessorBase):
    """Configuration of the ``distribution`` processor (histogram reference producer).

    Computes one histogram per (selection, column) on declared ranges. The histograms are ordinary
    metrics (``{col}_hist_*``), written to ``metrics.outputs``.

    Attributes:
        type: Processor type discriminator ("distribution").
        columns: Column input configuration (required).
        histogram: Bins and declared ranges.
    """

    type: Literal["distribution"] = "distribution"
    columns: ColumnsConfig = Field(description="Column input configuration (required).")
    histogram: DistributionHistogramConfig = Field(description="Bins and declared per-column ranges.")

    @model_validator(mode="before")
    @classmethod
    def _reject_removed_output(cls, data: Any) -> Any:
        """Explain the removed ``output:`` key instead of a generic "extra forbidden" error."""
        if isinstance(data, dict) and "output" in data:
            raise ValueError(
                "'output' was removed from the 'distribution' processor: its histograms are written "
                "to metrics.outputs as {column}_hist_* columns; remove 'output' and set metrics.outputs.path"
            )
        return data

    def has_literal_columns(self) -> bool:
        """Return True when ``columns.input`` can be checked at startup (no wildcard, no exclude)."""
        inputs = self.columns.input
        return bool(inputs) and not any(has_pattern(c) for c in inputs) and not self.columns.exclude

    @model_validator(mode="after")
    def _validate_ranges_match_columns(self) -> "DistributionProcessorConfig":
        """Literal inputs must equal the range columns (wildcards are checked at the first batch)."""
        if self.has_literal_columns():
            check_range_columns(list(self.columns.input), self.histogram.range_columns())
        return self


OUTPUT_NAME_HINT = "the output column is the processor's name; rename the processor"
"""Why an encoder rejects an output-name setting."""


class _EncoderBase(_ProcessorBase):
    """Common rules of the encoders (``pca``, ``tsne``, ``fourier`` and the text encoders).

    An encoder writes one column named after the processor, so
    ``columns.exclude`` (and ``prefix`` / ``suffix``, rejected by the base)
    would not apply to it. With ``literal_inputs``, ``columns.input`` must
    list column names, not patterns: the encoder's parameters are
    positional, and a pattern's order (the file's column order) could pair
    a column with the wrong parameter.
    """

    literal_inputs: ClassVar[bool] = False
    """True when ``columns.input`` must hold literal column names."""

    removed_keys: ClassVar[dict[str, str]] = {"embedding": OUTPUT_NAME_HINT}
    """Keys an earlier release accepted, with what to do instead."""

    @model_validator(mode="before")
    @classmethod
    def _no_removed_keys(cls, data: Any) -> Any:
        """Reject a removed key with a message saying what replaces it."""
        if isinstance(data, dict):
            removed = cls._removed_key(data)
            if removed:
                key, hint = removed
                raise ValueError(f"[{data.get('name')}] '{key}' was removed: {hint}")
        return data

    @classmethod
    def _removed_key(cls, data: dict[str, Any]) -> tuple[str, str] | None:
        """Return the first removed key ``data`` sets, with its hint, or None."""
        for key, hint in cls.removed_keys.items():
            if key in data:
                return key, hint
        return None

    @model_validator(mode="after")
    def _encoder_columns(self) -> "_EncoderBase":
        """No ``columns.exclude``; literal input names where the parameters are positional."""
        if self.columns is None:
            return self
        if self.columns.exclude:
            raise ValueError(
                f"[{self.name}] columns.exclude does not apply to '{self.type}': it writes one column named "
                "after the processor; list the input columns in columns.input"
            )
        if self.literal_inputs:
            patterns = [column for column in self.columns.input if has_pattern(column)]
            if patterns:
                raise ValueError(
                    f"[{self.name}] columns.input {patterns} is a pattern: '{self.type}' takes column names, "
                    "in the order of its parameters, and a pattern's order is the file's"
                )
        return self


class PcaParametersConfig(BaseModel):
    """Inline parameters of the ``pca`` encoder (``encoder:``).

    With D input values per row and k kept components, the output is
    ``((x - mean) / scale) @ components.T``, divided by
    ``sqrt(explained_variance)`` per component with ``whiten``.

    Attributes:
        mean: D values subtracted from each row.
        scale: D values (> 0) dividing each centred row; absent: 1.
        components: k rows of D values, the principal components.
        whiten: Divide each component by ``sqrt(explained_variance)``.
        explained_variance: k values (> 0), required with ``whiten``.
    """

    model_config = ConfigDict(extra="forbid")

    mean: list[float] = Field(min_length=1, description="D values subtracted from each row.")
    scale: list[float] | None = Field(
        default=None, description="D values (> 0) dividing each centred row; absent: no scaling."
    )
    components: list[list[float]] = Field(min_length=1, description="k rows of D values: the principal components.")
    whiten: bool = Field(default=False, description="Divide each component by sqrt(explained_variance).")
    explained_variance: list[float] | None = Field(
        default=None, description="k values (> 0), one per component; required with whiten."
    )


def _check_lengths(owner: str, parameters: PcaParametersConfig) -> None:
    """Every row of ``components`` and ``scale`` have ``len(mean)`` values; ``scale`` > 0."""
    width = len(parameters.mean)
    for row, values in enumerate(parameters.components):
        if len(values) != width:
            raise ValueError(
                f"{owner} encoder.components row {row} has {len(values)} values, expected {width} "
                "(the length of encoder.mean)"
            )
    if parameters.scale is not None:
        if len(parameters.scale) != width:
            raise ValueError(f"{owner} encoder.scale has {len(parameters.scale)} values, expected {width}")
        if min(parameters.scale) <= 0:
            raise ValueError(f"{owner} encoder.scale must be > 0 everywhere, got {parameters.scale}")


def _check_finite(owner: str, parameters: PcaParametersConfig) -> None:
    """No NaN or infinity in the parameters."""
    fields = {
        "mean": parameters.mean,
        "scale": parameters.scale or [],
        "components": [value for row in parameters.components for value in row],
        "explained_variance": parameters.explained_variance or [],
    }
    for field, values in fields.items():
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"{owner} encoder.{field} holds a non-finite value (NaN or infinity)")


def _check_whiten(owner: str, parameters: PcaParametersConfig) -> None:
    """``whiten`` needs one ``explained_variance`` > 0 per component; ``explained_variance`` needs ``whiten``."""
    variance = parameters.explained_variance
    if not parameters.whiten:
        if variance is not None:
            raise ValueError(
                f"{owner} encoder.explained_variance is only used with whiten: true; "
                "remove it or set encoder.whiten: true"
            )
        return
    k = len(parameters.components)
    if variance is None:
        raise ValueError(
            f"{owner} whiten: true needs encoder.explained_variance, one value per row of encoder.components ({k})"
        )
    if len(variance) != k:
        raise ValueError(f"{owner} encoder.explained_variance has {len(variance)} values, expected {k}")
    if min(variance) <= 0:
        raise ValueError(f"{owner} encoder.explained_variance must be > 0 everywhere, got {variance}")


class PcaEncoderConfig(_EncoderBase):
    """Configuration of the ``pca`` encoder (features).

    Projects the input rows on principal components given inline. The input
    is several scalar numeric columns, stacked in the order of
    ``columns.input``, or Embedding columns (on a time Series loader, the
    channels of the Samples), concatenated in that order. The output column
    is the processor's name.

    Attributes:
        type: Processor type discriminator ("pca").
        columns: The input column names (no pattern).
        encoder: The inline parameters.
    """

    literal_inputs: ClassVar[bool] = True
    removed_keys: ClassVar[dict[str, str]] = {
        "embedding": OUTPUT_NAME_HINT,
        "fit": "give the PCA parameters inline under encoder: (mean, components, ...)",
        "n_components": "encoder.components holds the kept components, one row each",
        "residual": "the encoder writes only the projection",
        "whiten": "set encoder.whiten (with encoder.explained_variance)",
    }

    type: Literal["pca"] = "pca"
    columns: ColumnsConfig = Field(
        description=(
            "Scalar numeric columns, in the order of encoder.mean, or Embedding columns (channels of Series "
            "Samples, for example), concatenated in this order."
        )
    )
    encoder: PcaParametersConfig = Field(description="The inline PCA parameters.")

    @model_validator(mode="after")
    def _check_encoder(self) -> "PcaEncoderConfig":
        """The parameters agree with each other, and with the number of input columns."""
        owner = f"[{self.name}]"
        inputs = list(self.columns.input)
        width = len(self.encoder.mean)
        if len(inputs) > width:
            raise ValueError(
                f"{owner} encoder.mean has {width} values, but there are {len(inputs)} input columns {inputs}; "
                "give one value per input value (per scalar column, or per list value of each Embedding column), "
                "in the order of columns.input"
            )
        _check_lengths(owner, self.encoder)
        _check_finite(owner, self.encoder)
        _check_whiten(owner, self.encoder)
        return self


def _one_text_column(kind: str, inputs: list[str]) -> None:
    """Reject anything but one input column for a text encoder."""
    if len(inputs) != 1:
        raise ValueError(f"a {kind} takes exactly one text input column, got {inputs}")


TEXT_TOKENS_BUILTINS = ("bert-base-uncased", "bert-base-multilingual-cased", "camembert-base")
"""Built-in tokenizer names of ``text_tokens`` (downloaded at a pinned commit on first use)."""


_ONE_TEXT_COLUMN = "Exactly one text input column."


TEXT_TOKENS_NORMS = {"frequency": "none", "sqrt_frequency": "none", "counts": "none", "binary": "none"}
"""Default ``norm`` of the ``text_tokens`` modes not listed: ``l2`` (``log1p``, ``tfidf``)."""


class DocumentFrequenciesConfig(BaseModel):
    """Reference counts of the ``text_tokens`` ``tfidf`` mode (``document_frequencies:``).

    Counted by the user on reference texts with the same tokenizer: the
    number of reference texts and, per token id, the number of reference
    texts containing that token. Given inline (``texts`` and ``tokens``) or
    as the path of a JSON file holding ``{"texts": N, "tokens": {"<id>": df}}``.
    A token id left out has df 0.

    Attributes:
        path: JSON file holding ``texts`` and ``tokens``.
        texts: Number of reference texts (N > 0).
        tokens: Token id to number of reference texts containing it (0 <= df <= N).
    """

    model_config = ConfigDict(extra="forbid")

    path: str | None = Field(
        default=None, min_length=1, description='JSON file holding {"texts": N, "tokens": {"<id>": df}}.'
    )
    texts: int | None = Field(default=None, gt=0, description="Number of reference texts (N).")
    tokens: dict[int, int] | None = Field(
        default=None, description="Token id to the number of reference texts containing it (df); absent: 0."
    )

    @model_validator(mode="after")
    def _path_or_inline(self) -> "DocumentFrequenciesConfig":
        """Either a file, or ``texts`` with ``tokens``; each df in [0, N], each id >= 0."""
        if self.path is not None:
            if self.texts is not None or self.tokens is not None:
                raise ValueError("document_frequencies takes either path, or texts and tokens, not both")
            return self
        if self.texts is None or self.tokens is None:
            raise ValueError("document_frequencies needs path, or both texts and tokens")
        negative = sorted(i for i in self.tokens if i < 0)
        if negative:
            raise ValueError(f"document_frequencies token ids must be >= 0, got {negative[:5]}")
        outside = sorted(i for i, df in self.tokens.items() if not 0 <= df <= self.texts)
        if outside:
            raise ValueError(
                f"document_frequencies of token ids {outside[:5]} are outside [0, texts = {self.texts}]: a token "
                "cannot be in more reference texts than there are"
            )
        return self


class TextTokensConfig(_EncoderBase):
    """Configuration of the ``text_tokens`` encoder (features).

    Turns each text of one string column into weighted token counts over the
    whole vocabulary of a Hugging Face tokenizer: one dimension per token id.
    The output column is the processor's name.

    Attributes:
        type: Processor type discriminator ("text_tokens").
        columns: Exactly one text input column.
        tokenizer: A built-in tokenizer name, or the path of a ``tokenizer.json`` file.
        mode: Weighting of the per-text token counts.
        norm: Normalization of each weighted vector; absent: ``l2`` for
            ``log1p`` and ``tfidf``, ``none`` for the other modes.
        tf: Count transform inside ``tfidf`` (``tfidf`` only).
        document_frequencies: Reference counts giving the idf (``tfidf`` only, required).
    """

    removed_keys: ClassVar[dict[str, str]] = {
        "embedding": "set mode at the top level; the vector covers the whole vocabulary, and the output column "
        "is the processor's name",
        "fit": "text_tokens counts over the tokenizer's whole vocabulary; no fit is read (tfidf takes its reference "
        "counts under document_frequencies)",
        "max_vocab": "the vector covers the tokenizer's whole vocabulary",
        "diagnostics": "the encoder writes only the token vector",
    }

    type: Literal["text_tokens"] = "text_tokens"
    columns: ColumnsConfig = Field(description=_ONE_TEXT_COLUMN)
    tokenizer: str = Field(
        min_length=1,
        description="A built-in tokenizer (" + ", ".join(TEXT_TOKENS_BUILTINS) + "), downloaded at a pinned commit "
        "on first use, or the path of a Hugging Face tokenizer.json file.",
    )
    mode: Literal["frequency", "sqrt_frequency", "counts", "log1p", "binary", "tfidf"] = Field(
        default="frequency",
        description="frequency: share of each token in the text; sqrt_frequency: its square root; counts: raw; "
        "log1p: ln(1 + count); binary: 1 if the token is present; tfidf: tf x idf from document_frequencies.",
    )
    norm: Literal["none", "l1", "l2"] | None = Field(
        default=None,
        description="Normalization of each weighted vector, applied after the weighting. "
        "Absent: l2 for log1p and tfidf, none for the other modes.",
    )
    tf: Literal["counts", "log1p", "binary"] | None = Field(
        default=None, description="tfidf only: the count transform multiplied by idf. Absent: counts."
    )
    document_frequencies: DocumentFrequenciesConfig | None = Field(
        default=None,
        description="tfidf only (required): the number of reference texts and, per token id, the number of "
        "reference texts containing it, counted with the same tokenizer.",
    )

    @model_validator(mode="after")
    def _one_input_column(self) -> "TextTokensConfig":
        """One text input column."""
        _one_text_column("text_tokens encoder", list(self.columns.input))
        return self

    @model_validator(mode="after")
    def _tfidf_keys(self) -> "TextTokensConfig":
        """``tf`` and ``document_frequencies`` with ``mode: tfidf`` only; tfidf needs the reference counts."""
        if self.mode == "tfidf":
            if self.document_frequencies is None:
                raise ValueError(
                    f"[{self.name}] mode tfidf needs document_frequencies: the number of reference texts and, "
                    "per token id, the number of reference texts containing it"
                )
            return self
        for key in ("tf", "document_frequencies"):
            if getattr(self, key) is not None:
                raise ValueError(f"[{self.name}] {key} applies to mode tfidf only, not to mode {self.mode}")
        return self

    @property
    def resolved_norm(self) -> str:
        """The norm applied: the one set, or the mode's default."""
        return self.norm or TEXT_TOKENS_NORMS.get(self.mode, "l2")

    @property
    def resolved_tf(self) -> str:
        """The tf transform of ``tfidf``: the one set, or ``counts``."""
        return self.tf or "counts"


class TextHashingConfig(_EncoderBase):
    """Configuration of the ``text_hashing`` encoder (features).

    Applies scikit-learn's ``HashingVectorizer`` to one string column, with
    the keys below (scikit-learn's names and defaults) and scikit-learn's
    defaults for the rest. The output column is the processor's name.

    Attributes:
        type: Processor type discriminator ("text_hashing").
        columns: Exactly one text input column.
        n_features: Number of columns of the output vector.
        analyzer: Whether the features are word n-grams or character n-grams.
        ngram_range: Lower and upper bound of the n-gram lengths.
        norm: Norm used to normalize each row, or None.
        alternate_sign: Whether a hash-dependent sign is applied to each feature.
        lowercase: Whether the texts are lowercased before tokenizing.
        binary: Whether every non-zero count is set to 1.
    """

    type: Literal["text_hashing"] = "text_hashing"
    columns: ColumnsConfig = Field(description=_ONE_TEXT_COLUMN)
    n_features: int = Field(gt=0, description="The number of features (columns) in the output vector.")
    analyzer: Literal["word", "char", "char_wb"] = Field(
        default="word",
        description="Whether the feature should be made of word or character n-grams; char_wb creates character "
        "n-grams only from text inside word boundaries.",
    )
    ngram_range: tuple[int, int] = Field(
        default=(1, 1),
        description="The lower and upper boundary of the range of n-values for the n-grams to be extracted.",
    )
    norm: Literal["l1", "l2"] | None = Field(
        default="l2", description="Norm used to normalize term vectors; null for no normalization."
    )
    alternate_sign: bool = Field(
        default=True,
        description="When true, an alternating sign is added to the features to approximately conserve the inner "
        "product in the hashed space even for small n_features.",
    )
    lowercase: bool = Field(default=True, description="Convert all characters to lowercase before tokenizing.")
    binary: bool = Field(
        default=False, description="If true, all non-zero counts are set to 1 (before the normalization)."
    )

    @model_validator(mode="after")
    def _check(self) -> "TextHashingConfig":
        """One text input column; 1 <= min <= max n-gram length."""
        _one_text_column("text_hashing encoder", list(self.columns.input))
        low, high = self.ngram_range
        if not 1 <= low <= high:
            raise ValueError(f"[{self.name}] ngram_range {list(self.ngram_range)}: give 1 <= min <= max")
        return self


TEXT_EMBEDDING_MODELS = ("antoinelouis/french-me5-small",)
"""Sentence-embedding models the ``text_embedding`` encoder accepts (downloaded at a pinned commit)."""


class TextEmbeddingConfig(_EncoderBase):
    """Configuration of the ``text_embedding`` encoder (features, ``dqm-ml-pytorch``).

    Turns each text of one string column into the sentence embedding of a
    built-in model, downloaded at a pinned commit on first use. The prompt,
    the revision and the width are fixed per model. The output column is the
    processor's name.

    Attributes:
        type: Processor type discriminator ("text_embedding").
        columns: Exactly one text input column.
        model: A model of ``TEXT_EMBEDDING_MODELS``.
    """

    removed_keys: ClassVar[dict[str, str]] = {
        "embedding": OUTPUT_NAME_HINT,
        "revision": "each model is downloaded at a commit pinned by dqm-ml",
        "prompt": "each model uses the prompt fixed by dqm-ml",
        "prompt_name": "each model uses the prompt fixed by dqm-ml",
        "dims": "each model gives vectors of a fixed width",
        "dtype": "the vectors are float32",
        "device": "set compute.device (or features.compute.device)",
    }

    type: Literal["text_embedding"] = "text_embedding"
    columns: ColumnsConfig = Field(description=_ONE_TEXT_COLUMN)
    model: str = Field(
        description="The sentence-embedding model: " + ", ".join(TEXT_EMBEDDING_MODELS) + ".",
    )

    @model_validator(mode="after")
    def _check(self) -> "TextEmbeddingConfig":
        """One text input column; a known model."""
        _one_text_column("text_embedding encoder", list(self.columns.input))
        if self.model not in TEXT_EMBEDDING_MODELS:
            raise ValueError(
                f"[{self.name}] model '{self.model}' is not supported; use one of: {', '.join(TEXT_EMBEDDING_MODELS)} "
                "(other names and paths are not accepted)"
            )
        return self


class TsneTransformConfig(BaseModel):
    """How the ``tsne`` encoder places new rows on the map (openTSNE's ``transform``).

    Attributes:
        perplexity: Neighbors of each new row among the reference rows.
        k: Reference neighbors used for the starting position.
        n_iter: Optimization iterations.
        learning_rate: Gradient-descent step.
        early_exaggeration_iter: Iterations with exaggerated attraction.
    """

    model_config = ConfigDict(extra="forbid")

    perplexity: float = Field(default=5.0, gt=0.0, description="Neighbors of each new row among the reference rows.")
    k: int = Field(default=25, ge=1, description="Reference neighbors used for the starting position.")
    n_iter: int = Field(default=250, ge=1, description="Optimization iterations.")
    learning_rate: float = Field(default=0.1, gt=0.0, description="Gradient-descent step.")
    early_exaggeration_iter: int = Field(default=0, ge=0, description="Iterations with exaggerated attraction.")


class TsneMapConfig(BaseModel):
    """The t-SNE map of the ``tsne`` encoder (``encoder:``).

    Attributes:
        path: Pickle (or joblib dump) of an ``openTSNE.TSNEEmbedding``
            built by the user. Loading a pickle runs code: load only maps
            you built or trust.
    """

    model_config = ConfigDict(extra="forbid")

    path: str = Field(
        min_length=1,
        description="Pickle or joblib dump of an openTSNE TSNEEmbedding; load only maps you built or trust.",
    )


TSNE_MAP_HINT = "the map is an openTSNE TSNEEmbedding you build and pickle; set encoder.path"


class TsneEncoderConfig(_EncoderBase):
    """Configuration of the ``tsne`` encoder (features).

    Places each input row on a t-SNE map built by the user with openTSNE
    and pickled, and emits its map coordinates. The input is several
    scalar numeric columns, in the order of the map's columns, or one
    Embedding column. The output column is the processor's name.

    Attributes:
        type: Processor type discriminator ("tsne").
        columns: The input column names (no pattern).
        encoder: The map file.
        transform: Placement settings (openTSNE's ``transform`` arguments).
    """

    literal_inputs: ClassVar[bool] = True
    removed_keys: ClassVar[dict[str, str]] = {
        "embedding": OUTPUT_NAME_HINT,
        "fit": TSNE_MAP_HINT,
        "match_ids": "every row is placed by transform; the original positions stay in the map",
        "novelty_distance": "the encoder writes only the map coordinates",
        "novelty_k": "the encoder writes only the map coordinates",
    }

    type: Literal["tsne"] = "tsne"
    columns: ColumnsConfig = Field(
        description="Scalar numeric columns, in the order of the map's columns, or one Embedding column."
    )
    encoder: TsneMapConfig = Field(description="The t-SNE map file.")
    transform: TsneTransformConfig = Field(default_factory=TsneTransformConfig)


class AngleConfig(_ProcessorBase):
    """Configuration of the ``angle`` transform (features).

    Writes the sine and the cosine of each input column, an angle in
    ``unit``, as two columns ``<column>_sin`` and ``<column>_cos`` (with
    ``columns.prefix`` / ``suffix``). A null stays null.

    Attributes:
        type: Processor type discriminator ("angle").
        columns: The angle columns (names or patterns), required.
        unit: The unit of the input angles, required: a wrong unit gives
            wrong values without any error.
    """

    type: Literal["angle"] = "angle"
    names_outputs_after_inputs: ClassVar[bool] = True

    columns: ColumnsConfig = Field(description="The numeric columns holding angles (names or patterns).")
    unit: Literal["degrees", "radians"] = Field(description="Unit of the input angles: degrees or radians.")

    @model_validator(mode="after")
    def _input_required(self) -> "AngleConfig":
        """The angle columns are named, never guessed."""
        if not self.columns.input:
            raise ValueError(f"[{self.name}] columns.input is required: list the column(s) holding the angles")
        return self


SeriesFeatureGroup = Literal["statistics", "derivatives", "integral"]
"""A group of Series Features."""

SERIES_FEATURE_GROUPS: tuple[SeriesFeatureGroup, ...] = ("statistics", "derivatives", "integral")
"""The groups of Series Features, in the order of their output columns."""


class SeriesFeaturesConfig(_ProcessorBase):
    """Configuration of the ``series_features`` processor (features).

    Summarizes each channel of each Sample of a time Series loader by five
    statistics (mean, std, min, max, median) of its values, of its first and
    second derivatives and of its cumulative integral, as float64 columns
    ``<channel>_<stat>``, ``<channel>_d1_<stat>``, ``<channel>_d2_<stat>``
    and ``<channel>_int_<stat>`` (with ``columns.prefix`` / ``suffix``).

    Attributes:
        type: Processor type discriminator ("series_features").
        columns: The channels to read (names or patterns); empty or unset:
            every channel of the selection.
        features: The groups of Features to compute.
    """

    type: Literal["series_features"] = "series_features"
    names_outputs_after_inputs: ClassVar[bool] = True

    features: list[SeriesFeatureGroup] = Field(
        default=list(SERIES_FEATURE_GROUPS),
        min_length=1,
        description="Groups of Features to compute per channel and Sample: statistics (mean, std, min, max, median "
        "of the values), derivatives (the same of the first and second derivatives), integral (the same of the "
        "cumulative integral).",
    )


class FourierKeepConfig(BaseModel):
    """Which Fourier coefficients the ``fourier`` encoder keeps (``keep:``).

    Attributes:
        first: The number of coefficients kept per channel, from the lowest
            frequency up, coefficient 0 (the mean) left out.
    """

    model_config = ConfigDict(extra="forbid")

    first: int = Field(
        default=16,
        ge=1,
        description="Coefficients kept per channel, from the lowest frequency up, coefficient 0 (the mean) left "
        "out; capped at W/2 for Samples of W steps.",
    )


class FourierConfig(_EncoderBase):
    """Configuration of the ``fourier`` encoder (features).

    Reads the channels of each Sample of a time Series loader, Samples of
    one width W, and writes the magnitudes of their first Fourier
    coefficients as one Embedding column named after the processor,
    channel after channel.

    Attributes:
        type: Processor type discriminator ("fourier").
        columns: The channels to read (names or patterns); empty or unset:
            every channel of the selection.
        detrend: What is removed from each channel of a Sample before the transform.
        taper: The window the Sample is multiplied by before the transform.
        values: What each kept coefficient gives: its magnitude, or the log of its power.
        keep: Which coefficients are kept.
    """

    type: Literal["fourier"] = "fourier"
    detrend: Literal["constant", "none"] = Field(
        default="constant", description="constant: each channel of a Sample minus its mean; none: as read."
    )
    taper: Literal["hann", "none"] = Field(
        default="hann", description="hann: the Sample multiplied by a Hann window, against leakage; none: as read."
    )
    values: Literal["magnitude", "log_power"] = Field(
        default="magnitude",
        description="magnitude: the amplitude of each frequency; log_power: ln(1 + amplitude squared).",
    )
    keep: FourierKeepConfig = Field(default_factory=FourierKeepConfig)


ProcessorConfig = Annotated[
    ImageFeaturesProcessorConfig
    | FeaturesEmbeddingsProcessorConfig
    | CompletenessProcessorConfig
    | RepresentativenessProcessorConfig
    | DiversityProcessorConfig
    | DistributionProcessorConfig
    | PcaEncoderConfig
    | TextTokensConfig
    | TextHashingConfig
    | TextEmbeddingConfig
    | TsneEncoderConfig
    | AngleConfig
    | SeriesFeaturesConfig
    | FourierConfig
    | DomainGapProcessorConfig,
    Field(discriminator="type"),
]


def luminosity_weights_of(proc: ImageFeaturesProcessorConfig) -> tuple[float, float, float]:
    """The RGB weights an ``image_features`` processor converts to gray with (BT.709 when unset)."""
    weights = proc.luminosity_weights
    if weights is None:
        return BT709_WEIGHTS
    if isinstance(weights, str):
        return _LUMINOSITY_STANDARDS[weights]
    red, green, blue = weights
    return (red, green, blue)
