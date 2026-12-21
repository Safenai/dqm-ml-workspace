"""Series reading: the job turns the step rows of a loader into Sample batches.

A loader with a ``series:`` block yields step rows, ``read_window`` at a
time. :class:`SeriesSelection` wraps each of its selections: it groups the
rows by Series id, carries an unfinished Series to the next read, checks and
sorts each Series once complete, and yields one row per Sample: a Window of
``read_window`` steps (``sample: window``) or the whole Series
(``sample: series``). A batch therefore holds complete Series only.
"""

from dataclasses import dataclass
import logging
from typing import Any

from dqm_ml_core.models.dataloaders import SeriesConfig
from dqm_ml_core.utils.series import series_slices
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

logger = logging.getLogger(__name__)

SERIES_METRICS = "series"
"""Name of the reserved entry holding the Series counts in each selection's metrics."""

_SECONDS = {"s": 1.0, "ms": 1e3, "us": 1e6, "ns": 1e9}
_FLOAT_STEP_RTOL = 1e-9  # float precision of the timestep values, not a tolerance on the data


def step_column(series: SeriesConfig) -> str:
    """Name of the column giving the constant step of each Sample."""
    return f"{series.timestep_column}_step"


def length_column(series: SeriesConfig) -> str:
    """Name of the column giving the number of steps of each whole Series (``sample: series``)."""
    return f"{series.timestep_column}_length"


def generated_columns(series: SeriesConfig) -> list[str]:
    """The columns the job adds to the Samples of a series selection."""
    columns = [step_column(series)]
    if series.sample == "series":
        columns.append(length_column(series))
    return columns


def sample_columns(columns: list[str], series: SeriesConfig) -> list[str]:
    """Map the columns of the step rows to the columns of the Sample batches.

    The Series id comes first; the timestep column is replaced by the step
    (and the length of whole Series); the other columns keep their order.

    Args:
        columns: The columns of the loader's data.
        series: The loader's ``series`` block.

    Returns:
        The columns of the Sample batches.
    """
    result = [series.series_id_column]
    for column in columns:
        if column == series.series_id_column:
            continue
        if column == series.timestep_column:
            result.extend(generated_columns(series))
        else:
            result.append(column)
    return result


def check_series_columns(loader: str, columns: list[str], series: SeriesConfig) -> None:
    """Check that the id, timestep and channel columns are in the loader's data.

    Args:
        loader: Name of the loader.
        columns: The columns of its data.
        series: Its ``series`` block.

    Raises:
        ValueError: Naming the loader and the first missing column, or a data
            column named like a column the job adds.
    """
    needed = [
        ("series_id_column", series.series_id_column),
        ("timestep_column", series.timestep_column),
        *(("channel", channel) for channel in series.channels),
    ]
    for role, column in needed:
        if column not in columns:
            raise ValueError(
                f"[{loader}] series {role} '{column}' is not in the data; available columns: {', '.join(columns)}"
            )
    for column in generated_columns(series):
        if column in columns:
            raise ValueError(
                f"[{loader}] the data already has a column '{column}', the name of the column the job adds to "
                "each Sample; rename it"
            )


@dataclass
class SeriesCounts:
    """What a series selection read, built and left out."""

    series: int = 0
    samples: int = 0
    reordered: int = 0
    longest: int = 0
    samples_dropped: int = 0
    short: int = 0
    short_steps: int = 0
    leftover_steps: int = 0

    def as_metrics(self, sample: str) -> dict[str, int]:
        """The counts written under the reserved ``series`` entry of the metrics output."""
        metrics = {
            "series_read": self.series,
            "series_samples": self.samples,
            "series_reordered": self.reordered,
            "series_longest": self.longest,
            "series_samples_dropped": self.samples_dropped,
        }
        if sample == "window":
            metrics.update(
                {
                    "series_short": self.short,
                    "series_short_steps": self.short_steps,
                    "series_leftover_steps": self.leftover_steps,
                }
            )
        return metrics


@dataclass
class _Samples:
    """The Samples of one complete Series."""

    first_row: pa.Table  # the Series' first row: its id and attributes
    count: int
    channels: dict[str, np.ndarray]  # (count, W) for Windows, (length,) for a whole Series
    step: float | None
    length: int


class SeriesSelection:
    """A selection of a series loader, yielding Sample batches built from its step rows."""

    def __init__(self, selection: Any, series: SeriesConfig, loader: str) -> None:
        """Wrap a selection of a series loader.

        Args:
            selection: The loader's selection (step rows).
            series: The loader's ``series`` block.
            loader: Name of the loader, used in messages.
        """
        self.name: str = selection.name
        self.decoders: dict[str, Any] = getattr(selection, "decoders", {})
        self.id_column = series.series_id_column
        self.series = series
        self.loader = loader
        self.counts = SeriesCounts()
        self._selection = selection
        self._schema_names: list[str] = []  # the columns of the step rows, in their order

    def bootstrap(self, columns_list: list[str]) -> None:
        """Ask the wrapped selection for the needed columns, plus the Series columns.

        Args:
            columns_list: The columns the processors need (empty: every column).
        """
        if not columns_list:
            self._selection.bootstrap([])
            return
        added = set(generated_columns(self.series))
        needed = [self.series.series_id_column, self.series.timestep_column, *self.series.channels]
        self._selection.bootstrap(list(dict.fromkeys([*needed, *(c for c in columns_list if c not in added)])))

    def get_nb_batches(self) -> int:
        """The number of reads of the wrapped selection (progress estimate)."""
        return int(self._selection.get_nb_batches())

    def __iter__(self) -> Any:
        """Yield one Sample batch per read that completes at least one Series.

        Yields:
            pyarrow.RecordBatch: One row per Sample.
        """
        self.counts = SeriesCounts()
        closed: set[Any] = set()
        carried: list[pa.RecordBatch] = []
        carried_id: Any = None
        index = 0
        for batch in self._selection:
            index += 1
            if index == 1:
                self._check_types(batch.schema)
                self._schema_names = list(batch.schema.names)
            self._check_no_null(batch, index)
            samples: list[_Samples] = []
            ids = batch.column(self.series.series_id_column)
            for run in series_slices(ids):
                run_id = ids[run.start].as_py()
                piece = batch.slice(run.start, run.stop - run.start)
                if carried and run_id == carried_id:
                    carried.append(piece)
                    continue
                if carried:
                    samples.extend(self._close(carried_id, carried))
                    closed.add(carried_id)
                if run_id in closed:
                    self._not_contiguous(run_id)
                carried_id, carried = run_id, [piece]
            sample_batch = self._sample_batch(samples)
            if sample_batch is not None:
                yield sample_batch
        if carried:
            sample_batch = self._sample_batch(list(self._close(carried_id, carried)))
            if sample_batch is not None:
                yield sample_batch
        self._report()

    def _not_contiguous(self, series_id: Any) -> None:
        series = self.series
        raise ValueError(
            f"[{self.loader}] series '{series_id}' comes back after other Series: rows of a Series must be "
            f"contiguous; sort the data by {series.series_id_column}, {series.timestep_column} once before DQM-ML"
        )

    def _check_types(self, schema: pa.Schema) -> None:
        """Check the timestep and channel types on the first read."""
        series = self.series
        check_series_columns(self.loader, list(schema.names), series)
        timestep = schema.field(series.timestep_column).type
        if not (
            pa.types.is_integer(timestep)
            or pa.types.is_floating(timestep)
            or pa.types.is_timestamp(timestep)
            or pa.types.is_duration(timestep)
        ):
            raise ValueError(
                f"[{self.loader}] timestep_column '{series.timestep_column}' has type {timestep}: "
                "it must hold numbers, timestamps or durations"
            )
        for channel in series.channels:
            kind = schema.field(channel).type
            if not (pa.types.is_integer(kind) or pa.types.is_floating(kind)):
                raise ValueError(f"[{self.loader}] channel '{channel}' has type {kind}: a channel must be numeric")

    def _check_no_null(self, batch: pa.RecordBatch, index: int) -> None:
        """A step row needs its Series id and its timestep."""
        for role, column in (
            ("series_id_column", self.series.series_id_column),
            ("timestep_column", self.series.timestep_column),
        ):
            if batch.column(column).null_count:
                raise ValueError(
                    f"[{self.loader}] {role} '{column}' has a null value in batch {index}: every step row needs "
                    "its Series id and its timestep"
                )

    def _timestep_numbers(self, column: pa.Array) -> tuple[np.ndarray, float, bool]:
        """The timesteps as numbers, the factor to seconds (1 for numbers) and whether they are floats."""
        kind = column.type
        if pa.types.is_timestamp(kind) or pa.types.is_duration(kind):
            values = np.asarray(column.cast(pa.int64()).to_numpy(zero_copy_only=False))
            return values, 1.0 / _SECONDS[kind.unit], False
        values = np.asarray(column.to_numpy(zero_copy_only=False))
        return values, 1.0, bool(pa.types.is_floating(kind))

    def _close(self, series_id: Any, pieces: list[pa.RecordBatch]) -> list[_Samples]:
        """Check, sort and cut one complete Series into its Samples."""
        table = pa.Table.from_batches(pieces).combine_chunks()
        self.counts.series += 1
        self.counts.longest = max(self.counts.longest, table.num_rows)
        times, to_seconds, is_float = self._timestep_numbers(table.column(self.series.timestep_column).chunk(0))
        diffs = np.diff(times)
        if diffs.size and (diffs < 0).any():
            order = np.argsort(times, kind="stable")
            table = table.take(pa.array(order))
            times = times[order]
            diffs = np.diff(times)
            self.counts.reordered += 1
        step = self._check_steps(series_id, table, diffs, is_float)
        self._check_attributes(series_id, table)
        return self._cut(series_id, table, None if step is None else float(step) * to_seconds)

    def _timestep_at(self, table: pa.Table, position: int) -> Any:
        return table.column(self.series.timestep_column)[position].as_py()

    def _check_steps(self, series_id: Any, table: pa.Table, diffs: np.ndarray, is_float: bool) -> Any:
        """No repeated timestep; every step equal to the first one. Returns the step (None for one row)."""
        column = self.series.timestep_column
        repeated = np.nonzero(diffs == 0)[0]
        if repeated.size:
            raise ValueError(
                f"[{self.loader}] series '{series_id}': timestep {self._timestep_at(table, int(repeated[0]))} "
                f"of '{column}' is repeated: each step of a Series needs its own timestep"
            )
        if not diffs.size:
            return None
        first = diffs[0]
        if is_float:
            irregular = np.nonzero(~np.isclose(diffs, first, rtol=_FLOAT_STEP_RTOL, atol=0.0))[0]
        else:
            irregular = np.nonzero(diffs != first)[0]
        if irregular.size:
            k = int(irregular[0])
            raise ValueError(
                f"[{self.loader}] series '{series_id}': steps of '{column}' are not regular: {first} expected "
                f"(first step), {diffs[k]} found at timestep {self._timestep_at(table, k + 1)} (step {k + 1} of the "
                "Series). A missing row breaks the regular steps; an id reused for several recordings too. Run "
                "Completeness on the step rows for the full counts, and fill the missing data before DQM-ML."
            )
        return first

    def _check_attributes(self, series_id: Any, table: pa.Table) -> None:
        """A column that is neither the id, the timestep nor a channel holds one value per Series."""
        series = self.series
        skip = {series.series_id_column, series.timestep_column, *series.channels}
        for name in table.column_names:
            if name in skip or table.num_rows < 2:
                continue
            column = table.column(name).chunk(0)
            try:
                varies = pc.count_distinct(column, mode="all").as_py() > 1
            except (pa.ArrowNotImplementedError, pa.ArrowInvalid):
                values = column.to_pylist()
                varies = any(value != values[0] for value in values[1:])
            if varies:
                raise ValueError(
                    f"[{self.loader}] series '{series_id}': column '{name}' varies inside the Series: a column read "
                    "with series is one value per Series, unless listed in series.channels; list it as a channel, "
                    "or leave it out of the columns read"
                )

    def _cut(self, series_id: Any, table: pa.Table, step: float | None) -> list[_Samples]:
        """Cut a sorted, checked Series into Windows, or keep it whole."""
        series = self.series
        length = table.num_rows
        values = {
            channel: np.asarray(
                pc.cast(table.column(channel).chunk(0), pa.float64()).to_numpy(zero_copy_only=False),
                dtype=np.float64,
            )
            for channel in series.channels
        }
        keep = [name for name in table.column_names if name not in (series.timestep_column, *series.channels)]
        first_row = table.select(keep).slice(0, 1)
        if series.sample == "series":
            starts = np.zeros(1, dtype=np.int64)
            missing = self._missing_rows(series_id, table, values, starts)
            if missing.any():
                return []
            return [_Samples(first_row, 1, values, step, length)]
        window = series.read_window
        count = length // window
        if count == 0:
            self.counts.short += 1
            self.counts.short_steps += length
            return []
        self.counts.leftover_steps += length - count * window
        windows = {channel: v[: count * window].reshape(count, window) for channel, v in values.items()}
        starts = np.arange(count, dtype=np.int64) * window
        missing = self._missing_rows(series_id, table, windows, starts)
        if missing.any():
            windows = {channel: v[~missing] for channel, v in windows.items()}
            count -= int(missing.sum())
            if count == 0:
                return []
        return [_Samples(first_row, count, windows, step, window)]

    def _missing_rows(
        self, series_id: Any, table: pa.Table, values: dict[str, np.ndarray], starts: np.ndarray
    ) -> np.ndarray:
        """Which Samples hold a missing value: stop (``fail``) or count them (``drop_sample``)."""
        missing = np.zeros(starts.size, dtype=bool)
        for channel, v in values.items():
            nan = np.isnan(v.reshape(starts.size, -1)).any(axis=1)
            if nan.any() and self.series.missing_values == "fail":
                start = int(starts[int(np.nonzero(nan)[0][0])])
                raise ValueError(
                    f"[{self.loader}] series '{series_id}': channel '{channel}' has a missing value in the Sample "
                    f"starting at timestep {self._timestep_at(table, start)}. Fill the missing data before DQM-ML, "
                    "or set series.missing_values: drop_sample to leave such Samples out; run Completeness on the "
                    "step rows to know how much is missing."
                )
            missing |= nan
        self.counts.samples_dropped += int(missing.sum())
        return missing

    def _sample_batch(self, samples: list[_Samples]) -> pa.RecordBatch | None:
        """One row per Sample of the Series closed during a read; None when none closed."""
        if not samples:
            return None
        series = self.series
        counts = np.array([s.count for s in samples], dtype=np.int64)
        total = int(counts.sum())
        self.counts.samples += total
        firsts = pa.concat_tables([s.first_row for s in samples], promote_options="default").combine_chunks()
        rows = firsts.take(pa.array(np.repeat(np.arange(len(samples)), counts)))
        step_values = np.repeat([np.nan if s.step is None else s.step for s in samples], counts)
        steps = pa.array(step_values, pa.float64(), mask=np.isnan(step_values))
        channels: dict[str, pa.Array] = {}
        for channel in series.channels:
            if series.sample == "window":
                flat = np.concatenate([s.channels[channel].reshape(-1) for s in samples])
                channels[channel] = pa.FixedSizeListArray.from_arrays(pa.array(flat), series.read_window)
            else:
                lengths = np.array([s.length for s in samples], dtype=np.int64)
                offsets = pa.array(np.concatenate([[0], np.cumsum(lengths)]), pa.int64())
                flat = np.concatenate([s.channels[channel] for s in samples])
                channels[channel] = pa.LargeListArray.from_arrays(offsets, pa.array(flat))
        columns: dict[str, Any] = {series.series_id_column: rows.column(series.series_id_column).chunk(0)}
        for name in self._schema_names:
            if name == series.series_id_column:
                continue
            if name == series.timestep_column:
                columns[step_column(series)] = steps
                if series.sample == "series":
                    columns[length_column(series)] = pa.array([s.length for s in samples], pa.int64())
            elif name in channels:
                columns[name] = channels[name]
            elif name in rows.column_names:
                columns[name] = rows.column(name).chunk(0)
        return pa.RecordBatch.from_pydict(columns)

    def _report(self) -> None:
        """Log the counts: INFO, WARNING when steps or Samples were left out."""
        counts = self.counts
        message = (
            f"[{self.loader}] selection '{self.name}': {counts.series} Series read, {counts.samples} Samples, "
            f"{counts.reordered} Series reordered by timestep, longest Series {counts.longest} steps"
        )
        dropped = []
        if counts.samples_dropped:
            dropped.append(f"{counts.samples_dropped} Samples with missing values left out")
        if counts.short:
            dropped.append(f"{counts.short} Series shorter than a Window ({counts.short_steps} steps) form no Sample")
        if counts.leftover_steps:
            dropped.append(f"{counts.leftover_steps} steps left at the end of Series form no Window")
        if dropped:
            logger.warning(f"{message}; {'; '.join(dropped)}")
        else:
            logger.info(message)
