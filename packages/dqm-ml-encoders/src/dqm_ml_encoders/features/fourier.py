"""Fourier encoder (``type: fourier``, features).

On a time Series loader each row of a batch is a Sample (a Window or a whole
Series) and each channel a list of values. This encoder describes which
rhythms each channel holds, and how strong they are, wherever they occur in
the Sample:

1. ``detrend: constant``: each channel of a Sample minus its mean;
2. ``taper: hann``: the Sample multiplied by a periodic Hann window, which
   reduces the leakage of a rhythm into the neighboring frequencies;
3. the real discrete Fourier transform along the steps (``scipy.fft.rfft``);
4. the first ``keep.first`` coefficients after coefficient 0 (the mean, a
   Feature of its own), at most W/2 for Samples of W steps; coefficient
   ``i`` is the frequency ``i / (W * step)``;
5. ``values: magnitude``: the amplitude of each coefficient, scaled so that
   a sine of amplitude A on coefficient ``i`` gives A there;
   ``values: log_power``: ``ln(1 + amplitude²)``.

Output: one column named after the processor, a ``FixedSizeList<float32>``
of width ``k * C``, channel-major (the k values of the first channel, then
of the next), which the Domain Gap reads as any Embedding. Its positions
mean the same frequencies only for Samples of one width W and one step: the
encoder keeps the first W, step and channels it sees, across selections,
and stops on a different one.
"""

import logging
from typing import TYPE_CHECKING, Any, NamedTuple

from dqm_ml_core.api.features_processor import FeaturesProcessor
from dqm_ml_core.models.processors import FourierConfig
from dqm_ml_core.utils.series import step_column, to_windows
import numpy as np
import pyarrow as pa
import scipy.fft
from scipy.signal import windows as tapers
from typing_extensions import override

if TYPE_CHECKING:
    from dqm_ml_core.models.dataloaders import SeriesConfig

logger = logging.getLogger(__name__)

MIN_STEPS = 2
"""The fewest steps of a Sample: one coefficient beyond the mean needs 2."""

_STEP_RTOL = 1e-9  # float precision of the steps, not a tolerance on the data


def kept_coefficients(first: int, width: int) -> int:
    """Return the number of coefficients kept per channel for Samples of ``width`` steps.

    Args:
        first: The configured ``keep.first``.
        width: W, the steps of each Sample.

    Returns:
        ``min(first, W // 2)``: the coefficients after coefficient 0 the real transform has.
    """
    return min(first, width // 2)


def fourier_embedding(
    windows: np.ndarray, first: int, detrend: str = "constant", taper: str = "hann", values: str = "magnitude"
) -> np.ndarray:
    """Return the Fourier Embedding of each Sample.

    Args:
        windows: The Samples, shape ``(n, W, C)``, W at least 2.
        first: The coefficients to keep per channel (capped at ``W // 2``).
        detrend: ``constant`` (each channel minus its mean) or ``none``.
        taper: ``hann`` (periodic Hann window) or ``none``.
        values: ``magnitude`` or ``log_power`` (``ln(1 + magnitude²)``).

    Returns:
        Shape ``(n, k * C)``, float64, channel-major: coefficients 1 to k of
        the first channel, then of the next.
    """
    n, width, channels = windows.shape
    k = kept_coefficients(first, width)
    signal = windows - windows.mean(axis=1, keepdims=True) if detrend == "constant" else windows
    weights = tapers.hann(width, sym=False) if taper == "hann" else np.ones(width)
    spectrum = scipy.fft.rfft(signal * weights[None, :, None], axis=1)[:, 1 : k + 1, :]
    # A sine of amplitude A on coefficient i gives A·Σw/2 there (A·Σw at W/2, the Nyquist frequency).
    scale = np.full(k, 2.0 / weights.sum())
    if width % 2 == 0 and k == width // 2:
        scale[-1] /= 2.0
    magnitude = np.abs(spectrum) * scale[None, :, None]
    result = np.log1p(magnitude * magnitude) if values == "log_power" else magnitude
    return np.ascontiguousarray(result.transpose(0, 2, 1)).reshape(n, channels * k)


def _is_list(kind: pa.DataType) -> bool:
    """Whether ``kind`` is a list type, the type of a channel."""
    return bool(pa.types.is_fixed_size_list(kind) or pa.types.is_list(kind) or pa.types.is_large_list(kind))


class _Reference(NamedTuple):
    """The width, step and channels of the first Samples encoded, and where they came from."""

    width: int
    step: float
    channels: tuple[str, ...]
    selection: str
    sample: str
    series: Any

    def describe(self) -> str:
        """The Series and the selection the Samples came from."""
        return f"series '{self.series}' (selection '{self.selection}')"


class FourierProcessor(FeaturesProcessor):
    """Magnitudes of the first Fourier coefficients of the channels of each time Series Sample."""

    def __init__(self, name: str = "fourier", config: dict[str, Any] | None = None) -> None:
        """Initialize the encoder.

        Args:
            name: Name of the processor (also the output column).
            config: Configuration dictionary validated by
                :class:`~dqm_ml_core.models.processors.FourierConfig`.
        """
        super().__init__(name, config)
        cfg = FourierConfig.model_validate({"type": "fourier", **self.config, "name": self.name})
        self.output_name: str = self.name
        self.detrend: str = cfg.detrend
        self.taper: str = cfg.taper
        self.values: str = cfg.values
        self.first: int = cfg.keep.first
        self._series: SeriesConfig | None = None
        self._loader_channels: list[str] = []
        self._selection = ""
        self._reference: _Reference | None = None
        self._cap_reported = False

    @override
    def check_row_loader(self, loader: str) -> None:
        """Refuse a loader without ``series``: its rows are not Samples of a Series.

        Args:
            loader: Name of the loader.

        Raises:
            ValueError: Naming the processor and the loader.
        """
        raise ValueError(
            f"[{self.name}] fourier reads time Series, and loader '{loader}' has no series block: add one to that "
            "loader, or run fourier in a job whose loaders all read Series"
        )

    @override
    def check_series_loader(self, loader: str, series: "SeriesConfig") -> None:
        """Learn the loader's channels, the default input.

        Args:
            loader: Name of the series loader.
            series: Its ``series`` block.
        """
        self._loader_channels = list(dict.fromkeys([*self._loader_channels, *series.channels]))

    @override
    def use_selection(self, name: str) -> None:
        """Receive the name of the next selection, to name it in a width or step mismatch.

        Args:
            name: The selection's name.
        """
        self._selection = name

    @override
    def use_series(self, series: "SeriesConfig | None") -> None:
        """Receive the ``series`` block of the next selection.

        Args:
            series: The loader's ``series`` block, or None on a row selection.
        """
        self._series = series

    @override
    def reset(self) -> None:
        """Keep the first width, step and channels: every selection must share them."""

    def _inputs(self, available: list[str] | None, generated: list[str] | None = None) -> list[str]:
        """The channels to read, as ``series_features`` resolves them.

        Empty ``columns.input``: every channel of the selection. Otherwise
        names as written, and patterns matched against the channels and the
        list columns generated before (``generated``).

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

    @override
    def generated_features(self) -> list[str]:
        """Return the Embedding column, named after the processor."""
        return [self.output_name]

    def _check_reference(self, current: _Reference) -> None:
        """Keep the first width, step and channels; stop on a different one, naming both Series and selections."""
        first = self._reference
        if first is None:
            self._reference = current
            return
        width, step, channels = current.width, current.step, list(current.channels)
        where = f"{first.describe()} and {current.describe()}"
        if first.width != width:
            advice = (
                "read the selections with the same read_window"
                if first.sample == current.sample == "window"
                else "use sample: window with one read_window, or resample the Series to one length before DQM-ML"
            )
            raise ValueError(
                f"[{self.name}] {where}: Samples of {first.width} steps, then of {width}: the Fourier coefficients "
                f"of different widths are different frequencies, and the Domain Gap needs one width; {advice}"
            )
        if not np.isclose(first.step, step, rtol=_STEP_RTOL, atol=0.0):
            raise ValueError(
                f"[{self.name}] {where}: Samples with a step of {first.step}, then of {step}: the Fourier "
                "coefficients of different steps are different frequencies; resample to one step before DQM-ML"
            )
        if first.channels != current.channels:
            raise ValueError(
                f"[{self.name}] {where}: channels {list(first.channels)}, then {channels}: the positions of the "
                "Embedding would mean different channels; give the channels by name in columns.input"
            )

    def _report_cap(self, width: int) -> None:
        """Warn once when Samples of ``width`` steps have fewer coefficients than ``keep.first``."""
        if self._cap_reported or self.first <= width // 2:
            return
        self._cap_reported = True
        logger.warning(
            "[%s] Samples of %d steps have %d Fourier coefficients beyond the mean: keep.first %d is capped at %d",
            self.name,
            width,
            width // 2,
            self.first,
            width // 2,
        )

    @override
    def compute_features(self, batch: pa.RecordBatch, prev_features: dict[str, pa.Array]) -> dict[str, pa.Array]:
        """Compute the Fourier Embedding of each Sample.

        Args:
            batch: A Sample batch: one row per Sample, one list column per channel.
            prev_features: Features already computed by preceding processors (a
                generated channel, such as the sine of an angle, is read from here).

        Returns:
            The Embedding, a ``FixedSizeList<float32>[k * C]`` named after the processor.

        Raises:
            ValueError: On a selection that is not read as Series; on an input
                column that is not a channel; on Samples of different widths,
                steps or channels (in the batch or against an earlier
                selection); on a Sample shorter than 2 steps; on a missing or
                infinite value, naming the Series.
        """
        series = self._series
        if series is None:
            raise ValueError(f"[{self.name}] fourier reads time Series: this selection has no series block")
        generated = [name for name, array in prev_features.items() if _is_list(array.type)]
        channels = self._inputs(batch.schema.names, generated)
        if not channels:
            raise ValueError(f"[{self.name}] no channel to read: columns.input matches none of the channels")
        ids = batch.column(series.series_id_column)
        try:
            windows = to_windows(batch, channels, id_column=series.series_id_column, features=prev_features)
        except (KeyError, TypeError) as exc:
            raise ValueError(f"[{self.name}] {exc.args[0]}") from exc
        except ValueError as exc:
            raise ValueError(
                f"[{self.name}] {exc.args[0]}: the Fourier coefficients of different lengths are different "
                "frequencies; use sample: window, or resample the Series to one length before DQM-ML"
            ) from exc
        n, width = windows.shape[0], windows.shape[1]
        if n == 0:
            return {}
        if width < MIN_STEPS:
            raise ValueError(
                f"[{self.name}] series '{ids[0].as_py()}' has {width} step: a Fourier coefficient beyond the mean "
                f"needs at least {MIN_STEPS}; leave Series this short out before DQM-ML"
            )
        bad = np.nonzero(~np.isfinite(windows).all(axis=(1, 2)))[0]
        if bad.size:
            raise ValueError(
                f"[{self.name}] series '{ids[int(bad[0])].as_py()}' has a missing or infinite value in "
                f"{channels}: fill the missing data before DQM-ML; run Completeness on the step rows to know how "
                "much is missing"
            )
        steps = np.asarray(batch.column(step_column(series)).to_numpy(zero_copy_only=False), dtype=np.float64)
        other = np.nonzero(~np.isclose(steps, steps[0], rtol=_STEP_RTOL, atol=0.0))[0]
        if other.size:
            row = int(other[0])
            raise ValueError(
                f"[{self.name}] series '{ids[0].as_py()}' has a step of {steps[0]}, series '{ids[row].as_py()}' "
                f"of {steps[row]}: the Fourier coefficients of different steps are different frequencies; resample "
                "to one step before DQM-ML"
            )
        reference = _Reference(width, float(steps[0]), tuple(channels), self._selection, series.sample, ids[0].as_py())
        self._check_reference(reference)
        self._report_cap(width)
        embedding = fourier_embedding(windows, self.first, self.detrend, self.taper, self.values)
        child = pa.array(embedding.reshape(-1).astype(np.float32), type=pa.float32())
        return {self.output_name: pa.FixedSizeListArray.from_arrays(child, embedding.shape[1])}
