"""Series Features (``type: series_features``, features).

On a time Series loader each row of a batch is a Sample (a Window or a whole
Series) and each channel a list of values. This processor summarizes each
channel of each Sample by five statistics, ``mean``, ``std`` (population,
``ddof=0``), ``min``, ``max`` and ``median``, taken over:

- ``statistics``: the values themselves, ``<channel>_<stat>``;
- ``derivatives``: the first and the second derivatives, forward
  differences divided by the constant step (``n - 1`` and ``n - 2`` values
  for a Sample of ``n`` steps), ``<channel>_d1_<stat>`` and
  ``<channel>_d2_<stat>``;
- ``integral``: the cumulative integral by the trapezoid rule, from 0 at the
  first step (``n`` values, the last one the total over the Sample),
  ``<channel>_int_<stat>``.

Every output is a float64 column, one value per Sample. All the Samples of
a batch are computed at once, through the offsets of the channel lists:
Samples of any length, nothing mixed across Samples.
"""

from typing import TYPE_CHECKING, Any

from dqm_ml_core.api.features_processor import FeaturesProcessor
from dqm_ml_core.models.processors import SERIES_FEATURE_GROUPS, SeriesFeaturesConfig
from dqm_ml_core.utils.series import step_column, to_series
import numpy as np
import pyarrow as pa
from typing_extensions import override

if TYPE_CHECKING:
    from dqm_ml_core.models.dataloaders import SeriesConfig

STATISTICS = ("mean", "std", "min", "max", "median")
"""The statistics of each summarized signal, in the order of the output columns."""

SIGNALS = {"statistics": ("",), "derivatives": ("d1_", "d2_"), "integral": ("int_",)}
"""The name part of the signals each group summarizes: the values, the two derivatives, the integral."""

MIN_STEPS = {"statistics": 1, "derivatives": 3, "integral": 1}
"""The fewest steps a Sample needs for each group: the second derivative needs 3."""


def feature_keys(groups: list[str]) -> list[str]:
    """Return the Feature names of ``groups`` (``mean``, ``d1_mean``, ``int_mean``, ...), in output order.

    Args:
        groups: Groups among ``statistics``, ``derivatives``, ``integral``.

    Returns:
        The Feature names, without the channel.
    """
    return [
        f"{signal}{stat}"
        for group in SERIES_FEATURE_GROUPS
        if group in groups
        for signal in SIGNALS[group]
        for stat in STATISTICS
    ]


def _segment_median(values: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """The median of each Sample and channel; NaN where a Sample holds a NaN, as ``np.median``."""
    lengths = np.diff(offsets)
    n, channels = lengths.size, values.shape[1]
    if np.all(lengths == lengths[0]):
        return np.asarray(np.median(values.reshape(n, int(lengths[0]), channels), axis=1))
    starts = offsets[:-1]
    low = starts + (lengths - 1) // 2
    high = starts + lengths // 2
    sample = np.repeat(np.arange(n), lengths)
    median = np.empty((n, channels), dtype=np.float64)
    for channel in range(channels):
        by_value = np.argsort(values[:, channel], kind="stable")
        order = by_value[np.argsort(sample[by_value], kind="stable")]  # by Sample, then by value
        ordered = values[order, channel]
        median[:, channel] = (ordered[low] + ordered[high]) / 2.0
    has_nan = np.add.reduceat(np.isnan(values), starts, axis=0) > 0
    median[has_nan] = np.nan
    return median


def segment_statistics(values: np.ndarray, offsets: np.ndarray) -> dict[str, np.ndarray]:
    """Return the five statistics of each Sample and channel.

    Args:
        values: The Samples one after the other, shape ``(total steps, C)``.
        offsets: Sample ``i`` is ``values[offsets[i]:offsets[i + 1]]``; every
            Sample holds at least one value.

    Returns:
        ``mean``, ``std`` (``ddof=0``), ``min``, ``max`` and ``median``, each of shape ``(n, C)``.
    """
    lengths = np.diff(offsets)
    if lengths.size == 0:
        return {stat: np.empty((0, values.shape[1]), dtype=np.float64) for stat in STATISTICS}
    starts = offsets[:-1]
    count = lengths[:, None].astype(np.float64)
    mean = np.add.reduceat(values, starts, axis=0) / count
    deviation = values - np.repeat(mean, lengths, axis=0)
    return {
        "mean": mean,
        "std": np.sqrt(np.add.reduceat(deviation * deviation, starts, axis=0) / count),
        "min": np.minimum.reduceat(values, starts, axis=0),
        "max": np.maximum.reduceat(values, starts, axis=0),
        "median": _segment_median(values, offsets),
    }


def _within(offsets: np.ndarray) -> np.ndarray:
    """For each pair of consecutive steps, whether both belong to the same Sample."""
    within = np.ones(max(int(offsets[-1]) - 1, 0), dtype=bool)
    within[offsets[1:-1] - 1] = False
    return within


def segment_diff(values: np.ndarray, offsets: np.ndarray, steps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the forward differences of each Sample divided by its step, and their offsets.

    Args:
        values: The Samples one after the other, shape ``(total steps, C)``.
        offsets: The Sample offsets; every Sample holds at least one value.
        steps: The constant step of each Sample, shape ``(n,)``.

    Returns:
        ``np.diff(sample, axis=0) / step`` for each Sample, one after the
        other (one value less per Sample), and their offsets.
    """
    lengths = np.diff(offsets)
    derivative = np.diff(values, axis=0)[_within(offsets)] / np.repeat(steps, lengths - 1)[:, None]
    return derivative, offsets - np.arange(offsets.size)


def _segment_cumsum(values: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """The cumulative sum inside each Sample, restarting at each Sample.

    Samples are summed side by side in blocks of similar length (lengths
    between two consecutive powers of 2, padded with zeros), so each sum
    runs over its own Sample only, as ``np.cumsum`` on that Sample.
    """
    lengths = np.diff(offsets)
    out = np.empty_like(values)
    if values.shape[0] == 0:
        return out
    size_class = np.ceil(np.log2(np.maximum(lengths, 1))).astype(np.int64)
    for size in np.unique(size_class[lengths > 0]):
        rows = np.nonzero((size_class == size) & (lengths > 0))[0]
        width = int(lengths[rows].max())
        positions = offsets[rows, None] + np.arange(width)
        valid = np.arange(width) < lengths[rows, None]
        block = np.where(valid[..., None], values[np.where(valid, positions, 0)], 0.0)
        out[positions[valid]] = np.cumsum(block, axis=1)[valid]
    return out


def segment_cumulative_trapezoid(values: np.ndarray, offsets: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """Return the cumulative integral of each Sample by the trapezoid rule, 0 at its first step.

    Args:
        values: The Samples one after the other, shape ``(total steps, C)``.
        offsets: The Sample offsets; every Sample holds at least one value.
        steps: The constant step of each Sample, shape ``(n,)``.

    Returns:
        The integral at each step, of the shape of ``values``: as
        ``scipy.integrate.cumulative_trapezoid(sample, dx=step, axis=0, initial=0)``.
    """
    lengths = np.diff(offsets)
    pairs = (values[1:] + values[:-1])[_within(offsets)]
    areas = np.repeat(steps, lengths - 1)[:, None] * pairs / 2.0
    integral = np.zeros_like(values)
    after_first = np.ones(values.shape[0], dtype=bool)
    after_first[offsets[:-1]] = False
    integral[after_first] = _segment_cumsum(areas, offsets - np.arange(offsets.size))
    return integral


def series_features(
    values: np.ndarray, offsets: np.ndarray, steps: np.ndarray, groups: list[str]
) -> dict[str, np.ndarray]:
    """Return the Series Features of each Sample and channel.

    Args:
        values: The Samples one after the other, shape ``(total steps, C)``.
        offsets: The Sample offsets; every Sample holds enough steps for ``groups``.
        steps: The constant step of each Sample, shape ``(n,)``.
        groups: Groups among ``statistics``, ``derivatives``, ``integral``.

    Returns:
        Each Feature of :func:`feature_keys` (``mean``, ``d1_mean``, ...), of shape ``(n, C)``.
    """
    result: dict[str, np.ndarray] = {}
    if "statistics" in groups:
        result.update(segment_statistics(values, offsets))
    if "derivatives" in groups:
        first, first_offsets = segment_diff(values, offsets, steps)
        second, second_offsets = segment_diff(first, first_offsets, steps)
        result.update({f"d1_{key}": stat for key, stat in segment_statistics(first, first_offsets).items()})
        result.update({f"d2_{key}": stat for key, stat in segment_statistics(second, second_offsets).items()})
    if "integral" in groups:
        integral = segment_cumulative_trapezoid(values, offsets, steps)
        result.update({f"int_{key}": stat for key, stat in segment_statistics(integral, offsets).items()})
    return result


def _is_list(kind: pa.DataType) -> bool:
    """Whether ``kind`` is a list type, the type of a channel."""
    return bool(pa.types.is_fixed_size_list(kind) or pa.types.is_list(kind) or pa.types.is_large_list(kind))


class SeriesFeaturesProcessor(FeaturesProcessor):
    """Statistics, derivatives and integral of the channels of each Sample of a time Series loader."""

    def __init__(self, name: str = "series_features", config: dict[str, Any] | None = None) -> None:
        """Initialize the processor.

        Args:
            name: Name of the processor.
            config: Configuration dictionary validated by
                :class:`~dqm_ml_core.models.processors.SeriesFeaturesConfig`.
        """
        super().__init__(name, config)
        cfg = SeriesFeaturesConfig.model_validate({"type": "series_features", **self.config, "name": self.name})
        self.groups: list[str] = [group for group in SERIES_FEATURE_GROUPS if group in cfg.features]
        self.keys = feature_keys(self.groups)
        self.min_steps = max(MIN_STEPS[group] for group in self.groups)
        self._series: SeriesConfig | None = None
        self._loader_channels: list[str] = []

    @override
    def check_row_loader(self, loader: str) -> None:
        """Refuse a loader without ``series``: its rows are not Samples of a Series.

        Args:
            loader: Name of the loader.

        Raises:
            ValueError: Naming the processor and the loader.
        """
        raise ValueError(
            f"[{self.name}] series_features reads time Series, and loader '{loader}' has no series block: add one "
            "to that loader, or run series_features in a job whose loaders all read Series"
        )

    @override
    def check_series_loader(self, loader: str, series: "SeriesConfig") -> None:
        """Refuse Windows too short for the second derivative; learn the loader's channels.

        Args:
            loader: Name of the series loader.
            series: Its ``series`` block.

        Raises:
            ValueError: With ``derivatives`` on, ``sample: window`` and ``read_window`` below 3.
        """
        if series.sample == "window" and series.read_window < self.min_steps:
            raise ValueError(
                f"[{self.name}] loader '{loader}' reads Windows of {series.read_window} steps: the second "
                f"derivative needs at least {self.min_steps}; set read_window to {self.min_steps} or more, or "
                "leave derivatives out of features"
            )
        self._loader_channels = list(dict.fromkeys([*self._loader_channels, *series.channels]))

    @override
    def use_series(self, series: "SeriesConfig | None") -> None:
        """Receive the ``series`` block of the next selection.

        Args:
            series: The loader's ``series`` block, or None on a row selection.
        """
        self._series = series

    def _inputs(self, available: list[str] | None, generated: list[str] | None = None) -> list[str]:
        """The channels to read.

        Empty ``columns.input``: every channel of the selection. Otherwise
        names as written, and patterns matched against the channels and the
        list columns generated before (``generated``); ``exclude`` applies.

        Args:
            available: The columns the channels are looked for in (None: every known channel).
            generated: The list columns generated by earlier processors.

        Returns:
            The input columns, in order.
        """
        pool = self._series.channels if self._series is not None else self._loader_channels
        channels = list(pool) if available is None else [column for column in pool if column in available]
        candidates = channels if not self.input_columns else [*channels, *(generated or [])]
        return self.resolve_input(candidates)

    def _outputs(self, column: str) -> list[str]:
        """The output names of ``column``, in the order of :attr:`keys`."""
        return [self._resolve_output_name(column, key) for key in self.keys]

    @override
    def generated_features(self) -> list[str]:
        """Return the output columns of the channels known at startup and of the columns written by name."""
        return [name for column in self._inputs(None) for name in self._outputs(column)]

    @override
    def generated_columns_in(self, available: list[str]) -> list[str]:
        """Return the output columns, the input patterns matched against the channels among ``available``.

        Args:
            available: The columns the input patterns are matched against.

        Returns:
            The Features of each input channel.
        """
        return [name for column in self._inputs(available) for name in self._outputs(column)]

    @override
    def compute_features(self, batch: pa.RecordBatch, prev_features: dict[str, pa.Array]) -> dict[str, pa.Array]:
        """Compute the Series Features of each channel of each Sample.

        Args:
            batch: A Sample batch: one row per Sample, one list column per channel.
            prev_features: Features already computed by preceding processors (a
                generated channel, such as the sine of an angle, is read from here).

        Returns:
            One float64 column per channel and Feature.

        Raises:
            ValueError: On a selection that is not read as Series, on an input
                column that is not a channel, or on a whole Series shorter than
                the Features need, naming it.
        """
        series = self._series
        if series is None:
            raise ValueError(f"[{self.name}] series_features reads time Series: this selection has no series block")
        generated = [name for name, array in prev_features.items() if _is_list(array.type)]
        channels = self._inputs(batch.schema.names, generated)
        if not channels:
            return {}
        try:
            values, offsets = to_series(batch, channels, features=prev_features)
        except (KeyError, TypeError) as exc:
            raise ValueError(f"[{self.name}] {exc.args[0]}") from exc
        lengths = np.diff(offsets)
        short = np.nonzero(lengths < self.min_steps)[0]
        if short.size:
            row = int(short[0])
            raise ValueError(
                f"[{self.name}] series '{batch.column(series.series_id_column)[row].as_py()}' has "
                f"{int(lengths[row])} step(s): the second derivative needs at least {self.min_steps}. Leave "
                "derivatives out of features, or leave Series this short out before DQM-ML"
            )
        step = batch.column(step_column(series))
        steps = np.asarray(step.to_numpy(zero_copy_only=False), dtype=np.float64)
        features = series_features(values, offsets, steps, self.groups)
        result: dict[str, pa.Array] = {}
        for index, channel in enumerate(channels):
            for key, name in zip(self.keys, self._outputs(channel), strict=True):
                result[name] = pa.array(features[key][:, index], type=pa.float64())
        return result
