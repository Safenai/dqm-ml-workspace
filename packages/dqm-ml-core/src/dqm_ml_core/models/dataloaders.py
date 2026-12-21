"""Data loading and transformation configuration models.

Defines models for filters, decoders, data splitting, column transformations,
and loader configurations for Parquet and CSV sources.
"""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from dqm_ml_core.models.global_ import StorageConfig
from dqm_ml_core.utils.matching import has_pattern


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


class SeriesConfig(BaseModel):
    """How a loader's step rows form Series, and which Sample the job builds from them."""

    model_config = ConfigDict(extra="forbid")

    series_id_column: str = Field(description="Column holding the Series id; the id of the Features rows.")
    timestep_column: str = Field(description="Column ordering the steps of a Series: numbers, timestamps or durations.")
    channels: list[str] = Field(
        min_length=1, description="Numeric columns read as the values of the Series, one per step (names, no patterns)."
    )
    read_window: int = Field(
        ge=2,
        description=(
            "Rows of each read, set once. sample: window: the size of each Window; "
            "sample: series: the read size (a longer Series waits in memory until complete)."
        ),
    )
    sample: Literal["window", "series"] = Field(
        description=(
            "window: each Sample is a Window of read_window steps, side by side (endless recording); "
            "series: each Sample is a whole Series, whatever its length."
        ),
    )
    missing_values: Literal["fail", "drop_sample"] = Field(
        default="fail",
        description="A null or NaN in a channel: fail stops the job; drop_sample leaves the Sample out and counts it.",
    )

    @model_validator(mode="after")
    def _distinct_columns(self) -> "SeriesConfig":
        """Channels are names, distinct from each other and from the id and timestep columns."""
        patterns = [channel for channel in self.channels if has_pattern(channel)]
        if patterns:
            raise ValueError(f"channels are column names, not patterns: {patterns}")
        if self.series_id_column == self.timestep_column:
            raise ValueError("series_id_column and timestep_column must be two columns")
        seen: set[str] = set()
        for channel in self.channels:
            if channel in (self.series_id_column, self.timestep_column):
                raise ValueError(f"channel '{channel}' is the series_id_column or the timestep_column")
            if channel in seen:
                raise ValueError(f"channel '{channel}' is listed twice")
            seen.add(channel)
        return self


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
    series: SeriesConfig | None = Field(
        default=None, description="Read the rows as steps of Series; each Features row is then a Sample."
    )

    @model_validator(mode="after")
    def _series_rules(self) -> "DataLoaderConfig":
        """A series loader reads ``read_window`` rows at a time and identifies its Samples by the Series id."""
        if self.series is None:
            return self
        if "batch_size" in self.model_fields_set:
            raise ValueError(
                f"loader '{self.name}': batch_size is not used on a series loader: each read is "
                f"series.read_window rows; remove batch_size"
            )
        if isinstance(self.id_column, str):
            raise ValueError(
                f"loader '{self.name}': id_column '{self.id_column}' on a series loader: the Features rows are "
                f"Samples and carry the Series id (series.series_id_column '{self.series.series_id_column}'); "
                "remove id_column"
            )
        return self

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
