"""Unit tests for the Fourier encoder (``fourier``).

A pure sine gives its amplitude on its coefficient; the constant detrend
removes a level the Hann taper would leak into coefficient 1; the Hann taper
reduces the leakage of a sine between two coefficients; ``keep.first`` is
capped at W/2; the output is channel-major; ``log_power`` is
``ln(1 + magnitude²)``. The encoder keeps the first width, step and channels
across selections and stops on a different one; Samples of different
lengths or steps in a batch, and missing values, stop it.
"""

import logging
from typing import Any

from dqm_ml_core.models.dataloaders import SeriesConfig
from dqm_ml_encoders import AngleProcessor, FourierProcessor
from dqm_ml_encoders.features.fourier import fourier_embedding
import numpy as np
import pyarrow as pa
import pytest

WIDTH = 64


def _sine(cycles: float, amplitude: float = 1.0, width: int = WIDTH) -> np.ndarray:
    """``cycles`` periods of a sine over ``width`` steps."""
    return amplitude * np.sin(2 * np.pi * cycles * np.arange(width) / width)


def _series(channels: list[str], sample: str = "window", read_window: int = WIDTH) -> SeriesConfig:
    return SeriesConfig(
        series_id_column="sid", timestep_column="t", channels=channels, read_window=read_window, sample=sample
    )


def _windows(channels: dict[str, np.ndarray], steps: list[float] | None = None) -> pa.RecordBatch:
    """One row per Window: id, each channel ``(n, W)`` as a FixedSizeList, the step."""
    n, width = next(iter(channels.values())).shape
    columns: dict[str, Any] = {"sid": [f"s{row}" for row in range(n)]}
    for name, values in channels.items():
        columns[name] = pa.FixedSizeListArray.from_arrays(pa.array(values.reshape(-1)), width)
    columns["t_step"] = pa.array(steps or [1.0] * n, pa.float64())
    return pa.RecordBatch.from_pydict(columns)


def _processor(config: dict[str, Any] | None = None, series: SeriesConfig | None = None) -> FourierProcessor:
    processor = FourierProcessor("spectrum", config or {})
    processor.use_selection("first")
    processor.use_series(series or _series(["x"]))
    return processor


def _embedding(processor: FourierProcessor, batch: pa.RecordBatch, prev: dict[str, pa.Array] | None = None) -> Any:
    out = processor.compute_features(batch, prev or {})["spectrum"]
    return np.asarray(out.values.to_numpy()).reshape(len(out), -1)


def test_pure_sine_peaks_at_its_coefficient() -> None:
    """A sine of amplitude 3 over 5 periods: 3 on coefficient 5; Hann spreads half of it to 4 and 6, nothing further."""
    batch = _windows({"x": _sine(5, 3.0)[None, :]})

    embedding = _embedding(_processor(), batch)[0]

    assert embedding.shape == (16,)
    assert np.argmax(embedding) == 4  # coefficient 5: coefficient 0 is dropped
    np.testing.assert_allclose(embedding[[3, 4, 5]], [1.5, 3.0, 1.5], atol=1e-5)
    np.testing.assert_allclose(np.delete(embedding, [3, 4, 5]), 0.0, atol=1e-5)

    flat = fourier_embedding(_sine(5, 3.0)[None, :, None], 16, taper="none")[0]
    np.testing.assert_allclose(flat[4], 3.0)
    np.testing.assert_allclose(np.delete(flat, 4), 0.0, atol=1e-12)


def test_detrend_removes_the_level_the_taper_leaks() -> None:
    """A level of 10 under the Hann taper leaks 10 into coefficient 1 without the detrend; none with it."""
    windows = (10.0 + _sine(5))[None, :, None]

    kept = fourier_embedding(windows, 8, detrend="none")[0]
    removed = fourier_embedding(windows, 8, detrend="constant")[0]

    assert kept[0] == pytest.approx(10.0)
    assert removed[0] == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(removed, fourier_embedding(_sine(5)[None, :, None], 8)[0], atol=1e-12)
    # Without the taper the level stays on coefficient 0, which is dropped.
    np.testing.assert_allclose(fourier_embedding(windows, 8, detrend="none", taper="none")[0][0], 0.0, atol=1e-12)


def test_hann_reduces_the_leakage() -> None:
    """A sine between coefficients 5 and 6 leaks far from them without the taper, much less with Hann."""
    windows = _sine(5.5)[None, :, None]
    far = slice(10, 16)  # coefficients 11 to 16

    plain = fourier_embedding(windows, 16, taper="none")[0]
    hann = fourier_embedding(windows, 16, taper="hann")[0]

    assert hann[far].max() < plain[far].max() / 10


def test_keep_first_is_capped_at_half_the_width(caplog: pytest.LogCaptureFixture) -> None:
    """Windows of 8 steps have 4 coefficients beyond the mean: 16 asked, 4 kept, one warning; the last is W/2."""
    processor = _processor({"keep": {"first": 16}}, _series(["x"], read_window=8))
    cosine = np.cos(np.pi * np.arange(8))  # alternates +1, -1: the frequency of coefficient W/2

    with caplog.at_level(logging.WARNING):
        embedding = _embedding(processor, _windows({"x": np.stack([cosine, cosine])}))
        _embedding(processor, _windows({"x": np.stack([cosine])}))

    assert embedding.shape == (2, 4)
    np.testing.assert_allclose(embedding[:, -1], 1.0)  # its amplitude, as on any other coefficient
    assert [r.getMessage() for r in caplog.records] == [
        "[spectrum] Samples of 8 steps have 4 Fourier coefficients beyond the mean: keep.first 16 is capped at 4"
    ]
    assert fourier_embedding(cosine[None, :, None], 16, taper="none")[0][-1] == pytest.approx(1.0)


def test_channel_major_order() -> None:
    """Channel ``x`` peaks on coefficient 2, ``y`` on 3: the k values of ``x`` come first, then those of ``y``."""
    processor = _processor({"keep": {"first": 4}, "columns": {"input": ["y", "x"]}}, _series(["x", "y"]))
    batch = _windows({"x": _sine(2)[None, :], "y": _sine(3)[None, :]})

    embedding = _embedding(processor, batch)[0]

    assert embedding.shape == (8,)
    assert np.argmax(embedding[:4]) == 2  # y first, as columns.input orders them
    assert np.argmax(embedding[4:]) == 1


def test_log_power() -> None:
    """``log_power`` is ``ln(1 + magnitude²)`` of the same coefficients."""
    batch = _windows({"x": np.stack([_sine(5, 3.0), _sine(2, 0.5) + _sine(7)])})

    magnitude = _embedding(_processor(), batch)
    log_power = _embedding(_processor({"values": "log_power"}), batch)

    np.testing.assert_allclose(log_power, np.log1p(magnitude.astype(np.float64) ** 2), rtol=1e-5, atol=1e-6)


def test_generated_angle_channel() -> None:
    """The sine written by ``angle`` on a channel is read as a channel."""
    angles = np.degrees(np.arange(WIDTH) * 2 * np.pi * 3 / WIDTH)
    batch = _windows({"heading": angles[None, :]})
    angle = AngleProcessor("turn", {"columns": {"input": ["heading"]}, "unit": "degrees"})
    prev = angle.compute_features(batch, {})
    processor = _processor({"columns": {"input": ["heading_sin"]}}, _series(["heading"]))

    embedding = _embedding(processor, batch, prev)[0]

    assert np.argmax(embedding) == 2
    assert embedding[2] == pytest.approx(1.0, abs=1e-5)


def test_width_and_step_are_kept_across_selections() -> None:
    """``reset`` keeps the first width and step: another width or step in a later selection stops, naming both."""
    processor = _processor(series=_series(["x"]))
    _embedding(processor, _windows({"x": _sine(5)[None, :]}))
    processor.reset()
    processor.use_selection("second")

    both = r"series 's0' \(selection 'first'\) and series 's0' \(selection 'second'\)"
    with pytest.raises(ValueError, match=both + r": Samples of 64 steps, then of 32"):
        _embedding(processor, _windows({"x": _sine(5, width=32)[None, :]}))
    with pytest.raises(ValueError, match=both + r": Samples with a step of 1.0, then of 0.5"):
        _embedding(processor, _windows({"x": _sine(5)[None, :]}, steps=[0.5]))

    processor.use_series(_series(["x", "y"]))
    with pytest.raises(ValueError, match=r"channels \['x'\], then \['x', 'y'\]"):
        _embedding(processor, _windows({"x": _sine(5)[None, :], "y": _sine(5)[None, :]}))


def test_mixed_steps_in_a_batch() -> None:
    """Two Samples with different steps stop the job, naming both Series."""
    batch = _windows({"x": np.stack([_sine(5), _sine(5)])}, steps=[1.0, 2.0])

    with pytest.raises(ValueError, match=r"series 's0' has a step of 1.0, series 's1' of 2.0"):
        _embedding(_processor(), batch)


def test_whole_series_of_different_lengths() -> None:
    """Whole Series of one length are encoded; of different lengths they stop, advising sample: window."""
    lengths = [32, 40]
    offsets = pa.array(np.concatenate([[0], np.cumsum(lengths)]), pa.int64())
    values = pa.array(np.concatenate([_sine(3, width=n) for n in lengths]))
    batch = pa.RecordBatch.from_pydict(
        {"sid": ["a", "b"], "x": pa.LargeListArray.from_arrays(offsets, values), "t_step": [1.0, 1.0]}
    )
    processor = _processor(series=_series(["x"], sample="series"))

    with pytest.raises(ValueError, match=r"series 'a' has 32 steps, series 'b' has 40.*use sample: window"):
        _embedding(processor, batch)

    same = pa.RecordBatch.from_pydict(
        {"sid": ["a"], "x": pa.LargeListArray.from_arrays(pa.array([0, 32], pa.int64()), values[:32]), "t_step": [1.0]}
    )
    assert np.argmax(_embedding(processor, same)[0]) == 2


def test_missing_value_names_the_series() -> None:
    """A NaN in a Sample stops the job, naming the Series."""
    values = np.stack([_sine(5), _sine(5)])
    values[1, 3] = np.nan

    with pytest.raises(ValueError, match=r"series 's1' has a missing or infinite value"):
        _embedding(_processor(), _windows({"x": values}))
