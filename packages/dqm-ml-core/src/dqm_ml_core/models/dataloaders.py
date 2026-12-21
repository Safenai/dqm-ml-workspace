"""Data loading and transformation configuration models.

Defines models for filters, decoders, data splitting, column transformations,
and loader configurations for Parquet and CSV sources.
"""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from dqm_ml_core.models.global_ import StorageConfig


class FilterConfig(BaseModel):
    """Row-level filter applied during data loading."""

    model_config = ConfigDict(extra="forbid")

    column: str = Field(description="Column name to filter on.")
    values: list[bool] | list[str] | list[int] | list[float] = Field(
        description="Value(s) to keep. Rows where column matches are included.",
    )


class DecoderConfig(BaseModel):
    """A column of the table holding encoded values (bytes) or file paths to decode."""

    model_config = ConfigDict(extra="forbid")

    column: str = Field(description="Column holding bytes or file paths.")
    prefix: str | None = Field(default=None, description="Prepended to each path before it is read.")
    type: Literal["image"] = Field(description="What the column holds.")
    mode: Literal["RGB", "L"] | None = Field(
        default=None,
        description="Image mode applied for every processor reading the column; L is gray with BT.709 weights.",
    )


class SplitConfig(BaseModel):
    """How to split data into named groups (e.g. train / test)."""

    model_config = ConfigDict(extra="forbid")

    by: str = Field(description="Column used to determine the split group.")
    values: list[str] | None = Field(
        default=None,
        description="Explicit list of split-group values to materialise. Auto-discovered if None.",
    )
    exclude: list[str] | None = Field(
        default=None,
        description="Split-group values to exclude (fnmatch patterns supported).",
    )


class TransformType(StrEnum):
    """Target data type for column transformations."""

    INT32 = "int32"
    INT64 = "int64"
    FLOAT32 = "float32"
    FLOAT64 = "float64"
    BOOL = "bool"
    STR = "str"
    CATEGORICAL = "categorical"


class TransformConfig(BaseModel):
    """Column type-casting transformation."""

    model_config = ConfigDict(extra="forbid")

    column: str = Field(description="Column name to transform.")
    to_type: TransformType = Field(description="Target data type.")
    in_place: bool = Field(default=False, description="Overwrite the original column in place.")


class DataLoaderConfig(BaseModel):
    """Configuration for a single loader (Parquet or CSV)."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="Unique name for this loader.")
    type: Literal["parquet", "csv"] = Field(description="Data file format.")
    path: str = Field(description="Glob pattern or path to data files.")
    id_column: str | Literal[False] | None = Field(
        default=None,
        description=(
            "Column used as row identifier; false: no id column, on purpose (no traceability). "
            "Unset is deprecated: required in the next release."
        ),
    )
    batch_size: int = Field(default=10000, description="Number of rows per batch.")
    filters: list[FilterConfig] | None = None
    decoders: list[DecoderConfig] | None = None
    split: SplitConfig | None = None
    transform: list[TransformConfig] | None = None
    storage: StorageConfig | None = None

    @field_validator("decoders")
    @classmethod
    def _one_decoder_per_column(cls, decoders: list[DecoderConfig] | None) -> list[DecoderConfig] | None:
        """A column is decoded one way only."""
        seen: set[str] = set()
        for decoder in decoders or []:
            if decoder.column in seen:
                raise ValueError(f"column '{decoder.column}' has more than one decoder")
            seen.add(decoder.column)
        return decoders


class PairsConfig(BaseModel):
    """The selection pairs compared by the gap processors."""

    model_config = ConfigDict(extra="forbid")

    include: list[list[str]] | None = Field(
        default=None,
        description="Pairs to compare: one or two selection names or patterns each. Omitted: every pair.",
    )
    exclude: list[list[str]] | None = Field(
        default=None,
        description="Pairs removed from include: one or two selection names or patterns each.",
    )

    @field_validator("include", "exclude")
    @classmethod
    def _one_or_two_names(cls, value: list[list[str]] | None) -> list[list[str]] | None:
        """Each entry holds one or two non-empty names; ``include`` is not empty."""
        if value is None:
            return value
        if not value:
            raise ValueError("an empty list compares nothing; omit it to compare every pair")
        for entry in value:
            if len(entry) not in (1, 2):
                raise ValueError(f"each entry holds one or two selection names, got {entry!r}")
            if any(not name for name in entry):
                raise ValueError(f"selection names must be non-empty, got {entry!r}")
        return value


class DataLoadersConfig(BaseModel):
    """The ``dataloaders`` section: the loaders of a job."""

    model_config = ConfigDict(extra="forbid")

    storage: StorageConfig | None = Field(
        default=None,
        description="Default storage config inherited by all loaders.",
    )
    loaders: list[DataLoaderConfig] = Field(description="List of loader configurations.")
    pairs: PairsConfig | None = Field(
        default=None,
        description="Selection pairs compared by the gap processors (default: every pair).",
    )
