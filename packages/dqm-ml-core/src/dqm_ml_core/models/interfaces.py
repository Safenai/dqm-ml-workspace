"""Pipeline interface configuration models.

Defines the three main pipeline interfaces (features, metrics, gap) each
composing storage, compute, error handling, outputs, and processor lists.
"""

import logging
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from dqm_ml_core.models.global_ import ImageErrorsConfig, StorageConfig
from dqm_ml_core.models.outputs import FeaturesOutputsConfig, GapOutputsConfig, MetricsOutputsConfig
from dqm_ml_core.models.processors import ProcessorConfig

logger = logging.getLogger(__name__)

_Action = Literal["silent_fail", "fail_fast"]


class _InterfaceComputeConfig(BaseModel):
    """The ``compute`` keys an interface applies to its processors: seed and thread cap."""

    model_config = ConfigDict(extra="forbid")

    seed: int | None = Field(default=None, description="Random seed of this interface's processors.")
    threads: int | None = Field(default=None, gt=0, description="CPU thread cap while this interface's processors run.")


class FeaturesComputeConfig(_InterfaceComputeConfig):
    """``features.compute``: seed, threads, device and the flush size of the features output."""

    device: Literal["auto", "cpu", "cuda"] | None = Field(
        default=None, description="Device of the features processors; 'auto' inherits the root."
    )
    max_memory: str | None = Field(
        default=None, description="Size of generated features held in memory before the features output is flushed."
    )


class MetricsComputeConfig(_InterfaceComputeConfig):
    """``metrics.compute``: seed and threads."""


class GapComputeConfig(_InterfaceComputeConfig):
    """``gap.compute``: seed and threads."""


class InterfaceTabularErrorsConfig(BaseModel):
    """``<interface>.errors.tabular``: the missing-column policy of the interface's processors."""

    model_config = ConfigDict(extra="forbid")

    on_missing_column: _Action | None = Field(
        default=None,
        description="Action when a named input column is not in the data of a selection: stop the job, or "
        "compute without it (no result when the processor cannot).",
    )


class FeaturesErrorsConfig(BaseModel):
    """``features.errors``: the image policies, the missing-column policy and the failure rate."""

    model_config = ConfigDict(extra="forbid")

    default: _Action | None = Field(default=None, description="Action of every policy left unset.")
    images: ImageErrorsConfig | None = None
    tabular: InterfaceTabularErrorsConfig | None = None
    max_failure_rate: float | None = Field(
        default=None, ge=0, le=1, description="Maximum share of failed images before the job aborts."
    )


class MetricsErrorsConfig(BaseModel):
    """``metrics.errors``: the missing-column policy of the metrics processors."""

    model_config = ConfigDict(extra="forbid")

    default: _Action | None = Field(default=None, description="Action of the policies left unset.")
    tabular: InterfaceTabularErrorsConfig | None = None


class GapErrorsConfig(BaseModel):
    """``gap.errors``: the missing-column policy of the gap processors."""

    model_config = ConfigDict(extra="forbid")

    default: _Action | None = Field(default=None, description="Action of the policies left unset.")
    tabular: InterfaceTabularErrorsConfig | None = None


_JOB_WIDE = "applies to the whole job"
_EVERY_INTERFACE: dict[str, str] = {
    "compute.log_level": f"{_JOB_WIDE}: set compute.log_level",
    "compute.progress_bar": f"{_JOB_WIDE}: set compute.progress_bar",
    "errors.tabular.on_file_not_found": "the loaders read the data once for every interface: "
    "set errors.tabular.on_file_not_found",
}
_NOT_FEATURES: dict[str, str] = {
    "compute.max_memory": "only the features output is flushed by size: set features.compute.max_memory "
    "or compute.max_memory",
    "errors.images": "only the features image processors read it: set features.errors.images or errors.images",
    "errors.max_failure_rate": "only image failures are counted, by the features image processors: "
    "set features.errors.max_failure_rate or errors.max_failure_rate",
}
_UNREAD: dict[str, dict[str, str]] = {
    "features": _EVERY_INTERFACE,
    "metrics": {
        **_EVERY_INTERFACE,
        **_NOT_FEATURES,
        "compute.device": "no metrics processor uses a device: remove it",
    },
    "gap": {
        **_EVERY_INTERFACE,
        **_NOT_FEATURES,
    },
}
"""Keys an interface block accepted without applying them, with the reason given when one is set."""

_IGNORED: dict[str, dict[str, tuple[str, str]]] = {
    "gap": {"compute": ("device", "has no effect: the gap processors run on CPU only")},
}
"""Keys an interface block accepts with a warning and drops: ``{interface: {block: (key, reason)}}``."""


def _set_paths(block: Any, prefix: str) -> list[str]:
    """The dotted key paths written in a raw config block."""
    if not isinstance(block, dict):
        return [prefix]
    return [path for key, value in block.items() for path in _set_paths(value, f"{prefix}.{key}")]


def reject_unread_keys(interface: str, data: Any) -> None:
    """Refuse a key the interface cannot apply, naming where to set it instead.

    Args:
        interface: ``features``, ``metrics`` or ``gap``.
        data: The raw interface block.

    Raises:
        ValueError: ``<interface>.<path>: <reason>`` for the first such key.
    """
    if not isinstance(data, dict):
        return
    unread = _UNREAD[interface]
    for block in ("compute", "errors"):
        for path in _set_paths(data.get(block), block) if data.get(block) is not None else []:
            reason = next((why for key, why in unread.items() if path == key or path.startswith(key + ".")), None)
            if reason:
                raise ValueError(f"{interface}.{path}: {reason}")


def drop_ignored_keys(interface: str, data: Any) -> Any:
    """Warn about, and remove, a key the interface accepts but does not apply.

    Args:
        interface: ``features``, ``metrics`` or ``gap``.
        data: The raw interface block.

    Returns:
        The block without those keys (a copy when one was removed).
    """
    if not isinstance(data, dict):
        return data
    for block, (key, reason) in _IGNORED.get(interface, {}).items():
        values = data.get(block)
        if isinstance(values, dict) and key in values:
            logger.warning("%s.%s.%s %s", interface, block, key, reason)
            data = {**data, block: {k: v for k, v in values.items() if k != key}}
    return data


_COMPUTE_OVERRIDE = "Compute override for this interface."
_ERRORS_OVERRIDE = "Error-handling override for this interface."


class _InterfaceBase(BaseModel):
    """Base for pipeline-interface configs (storage override, outputs, processors)."""

    model_config = ConfigDict(extra="forbid")

    storage: StorageConfig | None = Field(
        default=None,
        description="Storage override for this interface.",
    )


class FeaturesInterfaceConfig(_InterfaceBase):
    """Feature-extraction pipeline configuration."""

    compute: FeaturesComputeConfig | None = Field(default=None, description=_COMPUTE_OVERRIDE)
    errors: FeaturesErrorsConfig | None = Field(default=None, description=_ERRORS_OVERRIDE)

    @model_validator(mode="before")
    @classmethod
    def _reject_unread(cls, data: Any) -> Any:
        reject_unread_keys("features", data)
        return data

    outputs: FeaturesOutputsConfig | None = None
    processors: list[ProcessorConfig] = Field(default=[], description="Ordered list of feature processors.")


class MetricsInterfaceConfig(_InterfaceBase):
    """Metric-computation pipeline configuration."""

    compute: MetricsComputeConfig | None = Field(default=None, description=_COMPUTE_OVERRIDE)
    errors: MetricsErrorsConfig | None = Field(default=None, description=_ERRORS_OVERRIDE)

    @model_validator(mode="before")
    @classmethod
    def _reject_unread(cls, data: Any) -> Any:
        reject_unread_keys("metrics", data)
        return data

    outputs: MetricsOutputsConfig | None = None
    processors: list[ProcessorConfig] = Field(default=[], description="Ordered list of metric processors.")


class GapInterfaceConfig(_InterfaceBase):
    """Domain-gap computation pipeline configuration."""

    compute: GapComputeConfig | None = Field(default=None, description=_COMPUTE_OVERRIDE)
    errors: GapErrorsConfig | None = Field(default=None, description=_ERRORS_OVERRIDE)

    @model_validator(mode="before")
    @classmethod
    def _reject_unread(cls, data: Any) -> Any:
        reject_unread_keys("gap", data)
        return drop_ignored_keys("gap", data)

    outputs: GapOutputsConfig | None = None
    processors: list[ProcessorConfig] = Field(default=[], description="Ordered list of domain-gap processors.")
