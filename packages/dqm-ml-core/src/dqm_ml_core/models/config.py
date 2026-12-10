"""Root job configuration model for DQM-ML pipelines.

Defines the top-level JobConfig that composes all pipeline stage configurations
including storage, compute, error handling, data loading and processor
interfaces.
"""

from fnmatch import fnmatchcase
from typing import Any

from pydantic import BaseModel, ConfigDict, model_validator

from dqm_ml_core.models.dataloaders import DataLoadersConfig
from dqm_ml_core.models.global_ import ComputeConfig, ErrorsConfig, StorageConfig
from dqm_ml_core.models.interfaces import FeaturesInterfaceConfig, GapInterfaceConfig, MetricsInterfaceConfig
from dqm_ml_core.models.processors import BT709_WEIGHTS, ImageFeaturesProcessorConfig, luminosity_weights_of


class JobConfig(BaseModel):
    """Root configuration for a dqm-ml job. Each field maps to a pipeline stage."""

    model_config = ConfigDict(extra="forbid")

    storage: StorageConfig | None = None
    compute: ComputeConfig | None = None
    errors: ErrorsConfig | None = None
    dataloaders: DataLoadersConfig
    features: FeaturesInterfaceConfig | None = None
    metrics: MetricsInterfaceConfig | None = None
    gap: GapInterfaceConfig | None = None

    @model_validator(mode="before")
    @classmethod
    def _reject_removed_distributions(cls, data: Any) -> Any:
        """Explain the removed root ``distributions:`` list instead of a generic "extra forbidden" error."""
        if isinstance(data, dict) and "distributions" in data:
            raise ValueError("the top-level 'distributions:' list was removed")
        return data

    @model_validator(mode="after")
    def _require_metrics_outputs_for_distribution(self) -> "JobConfig":
        """``distribution`` processors write to ``metrics.outputs``, which must be set."""
        if self.metrics is None or self.metrics.outputs is not None:
            return self
        producers = [p.name for p in self.metrics.processors if p.type == "distribution"]
        if producers:
            raise ValueError(
                f"distribution processor(s) {producers} write their histograms to metrics.outputs; "
                "set metrics.outputs.path"
            )
        return self

    @model_validator(mode="after")
    def _grey_decoder_keeps_bt709(self) -> "JobConfig":
        """A column a decoder turns grey (BT.709) cannot be read with other ``luminosity_weights``."""
        grey = [
            (loader.name, decoder.column)
            for loader in self.dataloaders.loaders
            for decoder in loader.decoders or []
            if decoder.mode == "L"
        ]
        if not grey:
            return self
        for proc in self._image_features_processors():
            weights = luminosity_weights_of(proc)
            if weights == BT709_WEIGHTS:
                continue
            for loader_name, column in grey:
                if _reads_column(proc, column):
                    raise ValueError(
                        f"loader '{loader_name}' decodes column '{column}' with mode: L, read by "
                        f"image_features processor '{proc.name}' with luminosity_weights {proc.luminosity_weights}: "
                        "the decoder already converted to grey with BT.709; remove `mode: L` or `luminosity_weights`"
                    )
        return self

    def _image_features_processors(self) -> list[ImageFeaturesProcessorConfig]:
        """Every ``image_features`` processor of the job."""
        interfaces = [self.features, self.metrics, self.gap]
        return [
            proc
            for interface in interfaces
            if interface is not None
            for proc in getattr(interface, "processors", [])
            if isinstance(proc, ImageFeaturesProcessorConfig)
        ]


def _reads_column(proc: ImageFeaturesProcessorConfig, column: str) -> bool:
    """Whether the processor's ``columns.input`` (names or patterns), minus ``exclude``, reads ``column``."""
    columns = proc.columns
    inputs = columns.input if columns is not None else []
    included = not inputs or any(fnmatchcase(column, pattern) for pattern in inputs)
    excluded = any(fnmatchcase(column, pattern) for pattern in (columns.exclude or [])) if columns else False
    return included and not excluded
