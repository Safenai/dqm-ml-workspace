"""End-to-end test of time Series: a YAML job reads Series, writes Series Features and measures them.

A small generated recording: three splits of a few Series of 50 to 300
steps, every 0.5 s, with three channels: a speed, an altitude and a heading
in degrees; the altitude oscillates faster in the test split. One loader
reads Windows of 32 steps, another the whole Series; ``angle`` writes the
sine and the cosine of the heading, ``series_features`` summarizes every
channel (the sine and the cosine included), and Completeness reads Series
Features. Another job encodes the Windows with ``fourier`` and measures the
Domain Gap between the splits on that Embedding; a third projects the
Windows with ``pca`` and measures the Domain Gap on the projection.
"""

from pathlib import Path
from typing import Any

from dqm_ml_job.cli import execute
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tests.utils.seeds import get_test_seed
import yaml

SPLITS = ("train", "val", "test")
ALTITUDE_PERIOD = {"train": 20.0, "val": 20.0, "test": 4.0}
"""Steps per radian of the altitude oscillation: faster in the test split."""
SERIES_PER_SPLIT = 4
WINDOW = 32
STEP = 0.5


def _recording(path: Path) -> dict[str, list[int]]:
    """Write the step rows, Series after Series; return the lengths of the Series of each split."""
    rng = np.random.default_rng(get_test_seed())
    columns: dict[str, list] = {"trip": [], "t": [], "split": [], "speed": [], "altitude": [], "heading": []}
    lengths: dict[str, list[int]] = {split: [] for split in SPLITS}
    for split in SPLITS:
        for index in range(SERIES_PER_SPLIT):
            length = int(rng.integers(50, 301))
            lengths[split].append(length)
            columns["trip"] += [f"{split}-{index}"] * length
            columns["t"] += list(np.arange(length) * STEP)
            columns["split"] += [split] * length
            columns["speed"] += list(10.0 + np.cumsum(rng.normal(0.0, 0.2, length)))
            columns["altitude"] += list(100.0 + 5.0 * np.sin(np.arange(length) / ALTITUDE_PERIOD[split]))
            columns["heading"] += list(np.mod(350.0 + np.cumsum(rng.normal(0.0, 2.0, length)), 360.0))
    pq.write_table(pa.table(columns), path)
    return lengths


def _loader(name: str, data: Path, sample: str) -> dict:
    return {
        "name": name,
        "type": "parquet",
        "path": str(data),
        "split": {"by": "split", "values": list(SPLITS)},
        "series": {
            "series_id_column": "trip",
            "timestep_column": "t",
            "channels": ["speed", "altitude", "heading"],
            "read_window": WINDOW,
            "sample": sample,
        },
    }


def test_series_features_on_windows_and_whole_series(tmp_path: Path) -> None:
    """One Features row per Sample with its Series id; Series Features computed; counts in the metrics output."""
    data = tmp_path / "recording.parquet"
    lengths = _recording(data)
    measured = ["speed_mean", "altitude_d1_max", "heading_sin_int_max", "heading_cos_std"]
    config = {
        "compute": {"progress_bar": False, "seed": 42},
        "dataloaders": {"loaders": [_loader("windows", data, "window"), _loader("trips", data, "series")]},
        "features": {
            "outputs": {"path": str(tmp_path / "features_{}-{}.parquet"), "exclude": ["speed", "altitude", "heading"]},
            "processors": [
                {"name": "heading_angle", "type": "angle", "columns": {"input": ["heading"]}, "unit": "degrees"},
                {
                    "name": "summary",
                    "type": "series_features",
                    "columns": {"input": ["speed", "altitude", "heading_sin", "heading_cos"]},
                },
            ],
        },
        "metrics": {
            "outputs": {"path": str(tmp_path / "metrics.parquet")},
            "processors": [{"name": "complete", "type": "completeness", "columns": {"input": measured}}],
        },
    }
    config_path = tmp_path / "series.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))

    execute(["-p", str(config_path)])

    metrics = pq.read_table(tmp_path / "metrics.parquet").to_pylist()
    by_selection = {row["selection"]: row for row in metrics}
    for split in SPLITS:
        windows = pa.concat_tables(
            [pq.read_table(p) for p in sorted(tmp_path.glob(f"features_windows_{split}-*.parquet"))]
        )
        expected = [f"{split}-{index}" for index, n in enumerate(lengths[split]) for _ in range(n // WINDOW)]
        assert windows.column("trip").to_pylist() == expected
        np.testing.assert_allclose(windows.column("t_step").to_numpy(), STEP)
        assert windows.column("heading_sin_max").to_numpy().max() <= 1.0
        assert by_selection[f"windows_{split}"]["series_samples"] == len(expected)

        trips = pa.concat_tables([pq.read_table(p) for p in sorted(tmp_path.glob(f"features_trips_{split}-*.parquet"))])
        assert trips.column("trip").to_pylist() == [f"{split}-{index}" for index in range(SERIES_PER_SPLIT)]
        assert trips.column("t_length").to_pylist() == lengths[split]
        assert by_selection[f"trips_{split}"]["series_samples"] == SERIES_PER_SPLIT
        for name in ("windows", "trips"):
            for column in measured:
                assert by_selection[f"{name}_{split}"][f"completeness_{column}"] == 1.0


def test_fourier_and_domain_gap_on_windows(tmp_path: Path) -> None:
    """``fourier`` on the Windows, then ``domain_gap`` between the splits: the test split, faster, stands out."""
    data = tmp_path / "recording.parquet"
    _recording(data)
    channels = ["speed", "altitude", "heading_sin", "heading_cos"]
    config = {
        "compute": {"progress_bar": False, "seed": 42},
        "dataloaders": {"loaders": [_loader("windows", data, "window")]},
        "features": {
            "outputs": {"path": str(tmp_path / "features_{}-{}.parquet"), "exclude": ["speed", "altitude", "heading"]},
            "processors": [
                {"name": "heading_angle", "type": "angle", "columns": {"input": ["heading"]}, "unit": "degrees"},
                {"name": "spectrum", "type": "fourier", "columns": {"input": channels}, "keep": {"first": 8}},
            ],
        },
        "gap": {
            "outputs": {"path": str(tmp_path / "gap.parquet")},
            "processors": [
                {
                    "name": "spectrum_gap",
                    "type": "domain_gap",
                    "columns": {"input": ["spectrum"]},
                    "distance": {"metric": "mmd_linear"},
                }
            ],
        },
    }
    config_path = tmp_path / "fourier.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))

    execute(["-p", str(config_path)])

    windows = pa.concat_tables([pq.read_table(p) for p in sorted(tmp_path.glob("features_windows_test-*.parquet"))])
    assert windows.schema.field("spectrum").type == pa.list_(pa.float32(), 8 * len(channels))
    gap = pq.read_table(tmp_path / "gap.parquet").to_pylist()
    scores = {frozenset((row["selection_source"], row["selection_target"])): row["mmd_linear"] for row in gap}
    same = scores[frozenset(("windows_train", "windows_val"))]
    assert same < scores[frozenset(("windows_train", "windows_test"))] / 5
    assert same < scores[frozenset(("windows_val", "windows_test"))] / 5


def _train_windows(data: Path, channels: dict[str, Any]) -> np.ndarray:
    """The train Windows read from the step rows, channel-major: the steps of each channel, one after the other."""
    table = pq.read_table(data).to_pandas()
    rows = []
    for _, steps in table[table["split"] == "train"].groupby("trip", sort=False):
        for start in range(0, len(steps) - WINDOW + 1, WINDOW):
            window = steps.iloc[start : start + WINDOW]
            rows.append(np.concatenate([channels[name](window) for name in channels]))
    return np.asarray(rows)


def test_pca_and_domain_gap_on_windows(tmp_path: Path) -> None:
    """``pca`` on the Windows of two channels, fitted outside on the train Windows, then ``domain_gap`` on it.

    Each Window is read channel-major, all the steps of the altitude, then of
    the sine of the heading: the projection equals the external fit's. The sine is written by
    ``angle``; the fit computes it the same way.
    """
    data = tmp_path / "recording.parquet"
    _recording(data)
    channels = ["altitude", "heading_sin"]
    train = _train_windows(
        data,
        {
            "altitude": lambda window: window["altitude"].to_numpy(),
            "heading_sin": lambda window: np.sin(np.deg2rad(window["heading"].to_numpy())),
        },
    )
    mean = train.mean(axis=0)
    components = np.linalg.svd(train - mean, full_matrices=False)[2][:4]
    config = {
        "compute": {"progress_bar": False, "seed": 42},
        "dataloaders": {"loaders": [_loader("windows", data, "window")]},
        "features": {
            "outputs": {"path": str(tmp_path / "features_{}-{}.parquet"), "exclude": ["speed", "altitude", "heading"]},
            "processors": [
                {"name": "heading_angle", "type": "angle", "columns": {"input": ["heading"]}, "unit": "degrees"},
                {
                    "name": "shape",
                    "type": "pca",
                    "columns": {"input": channels},
                    "encoder": {"mean": mean.tolist(), "components": components.tolist()},
                },
            ],
        },
        "gap": {
            "outputs": {"path": str(tmp_path / "gap.parquet")},
            "processors": [
                {
                    "name": "shape_gap",
                    "type": "domain_gap",
                    "columns": {"input": ["shape"]},
                    "distance": {"metric": "mmd_linear"},
                }
            ],
        },
    }
    config_path = tmp_path / "pca.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))

    execute(["-p", str(config_path)])

    windows = pa.concat_tables([pq.read_table(p) for p in sorted(tmp_path.glob("features_windows_train-*.parquet"))])
    projected = np.asarray(windows.column("shape").combine_chunks().values.to_numpy()).reshape(windows.num_rows, 4)
    np.testing.assert_allclose(projected, (train - mean) @ components.T, rtol=1e-4, atol=1e-3)
    gap = pq.read_table(tmp_path / "gap.parquet").to_pylist()
    pairs = {frozenset((row["selection_source"], row["selection_target"])) for row in gap}
    assert len(pairs) == 3
    assert all(np.isfinite(row["mmd_linear"]) for row in gap)
