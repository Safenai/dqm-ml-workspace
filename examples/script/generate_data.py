"""Generate synthetic parquet data for DQM-ML examples.

Produces six datasets and a t-SNE map:

1. ``large_test_2m.parquet``  (2M rows)
   Tabular metadata with quality scores, class labels, and NaN values.

2. ``samples_with_images.parquet``  (1200 rows)
    Small synthetic images (32x32 PNG bytes) with metadata for visual-features,
   embeddings, and domain-gap examples.

3. ``texts.parquet``  (3000 rows)
   Short synthetic incident reports in English, split train/test/val, for
   the tokenizer examples. ``test`` follows the training vocabulary;
   ``val`` mentions sensors and calibration more often and uses words the
   training reports never use.

4. ``embeddings.parquet``  (6000 rows)
   A 16-wide float32 ``embedding`` column of six class clusters, split
   train/test/val, for the t-SNE examples. ``test`` follows the training
   clusters; half of ``val`` comes from a seventh cluster absent from the
   training rows.

5. ``tabular.parquet``  (100,000 rows)
   Null-free tabular metadata, split train/test, with the column names and
   ranges of ``large_test_2m``, for the PCA and gap examples. ``test`` is
   brighter and more contrasted than ``train`` (photometric shift); blur and
   sharpness follow the same distribution in both splits (no focus shift).

6. ``tsne_map.pkl``
   An openTSNE map built on 1,000 training rows of ``embeddings.parquet``,
   for the t-SNE example. Skipped when openTSNE is not installed
   (``pip install "dqm-ml[encoders]"``).

7. ``series.parquet``  (4,000 rows)
   500 climbs (Series), split train/test, as a user prepares them for a
   PCA: each climb, recorded every second for 60 to 240 s, is resampled to
   8 points over its duration, and each channel (``altitude``, ``speed``)
   standardized within the climb. One row per point (``climb_id``, ``t``
   from 0 to 7), the duration in seconds (``duration_s``) on every row of
   the climb. ``test`` climbs reach their altitude earlier (another shape).

Usage::

    python examples/script/generate_data.py

Run once before using any config in ``examples/config/scenario/``.
"""

import io
import pickle
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from PIL import Image

_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data"
_SEED = 42

# ── Tabular dataset ──────────────────────────────────────────────────

_NROWS = 2_000_000


def _generate_tabular_dataset() -> None:
    path = _OUTPUT_DIR / "large_test_2m.parquet"
    rng = np.random.default_rng(_SEED)

    # imbalanced class distribution
    class_names = (
        ["bird"] * 4  # 40 %
        + ["cat", "dog", "horse"] * 1  # 30 %
        + ["cow", "sheep", "pig", "chicken", "fish", "goat"]  # 30 %
    )
    class_name = rng.choice(class_names, size=_NROWS)

    # imbalanced sample-type split
    sample_type = rng.choice(
        ["train", "test", "val"],
        size=_NROWS,
        p=[0.70, 0.20, 0.10],
    )

    # Beta-based quality scores — clearly non-normal distributions
    def _beta(a: float, b: float, size: int) -> np.ndarray:
        return rng.beta(a, b, size=size).astype(np.float64)

    brightness = _beta(2.0, 2.0, _NROWS)  # symmetric mound, not quite normal
    blur_score = _beta(0.5, 0.5, _NROWS)  # U-shaped (bimodal)
    contrast = _beta(2.0, 5.0, _NROWS)  # right-skewed
    sharpness = _beta(0.8, 0.8, _NROWS)  # plateau / slightly U-shaped

    # quality_score: mixture of two betas
    half = _NROWS // 2
    qs_a = rng.beta(0.8, 0.8, size=half)
    qs_b = rng.beta(2.0, 5.0, size=_NROWS - half)
    quality_score = np.concatenate([qs_a, qs_b]).astype(np.float64)
    rng.shuffle(quality_score)

    data = {
        "sample_id": np.arange(_NROWS, dtype=np.int64),
        "class_id": np.array([class_names.index(c) for c in class_name], dtype=np.int64),
        "class_name": class_name,
        "image_size": rng.integers(256, 1024, size=_NROWS, dtype=np.int64),
        "brightness": brightness,
        "contrast": contrast,
        "blur_score": blur_score,
        "sharpness": sharpness,
        "quality_score": quality_score,
        "file_name": np.array([f"img_{i:07d}.jpg" for i in range(_NROWS)]),
        "sample_type": sample_type,
        "transform_id": rng.integers(0, 10, size=_NROWS, dtype=np.int64),
    }

    # per-column NaN rates: 0 %, 2 %, 12 %, 4 %, 1.5 %
    # Use explicit mask so NaN becomes a true Arrow null (not float NaN)
    nan_spec = {
        "brightness": 0.00,
        "blur_score": 0.02,
        "contrast": 0.12,
        "sharpness": 0.04,
        "quality_score": 0.015,
    }
    for col, rate in nan_spec.items():
        arr = data[col].copy()
        if rate > 0:
            mask = rng.random(_NROWS) < rate
            data[col] = pa.array(arr, mask=mask)
        else:
            data[col] = pa.array(arr)

    pq.write_table(pa.table(data), path)
    print(f"Wrote {_NROWS:,} rows to {path}  ({path.stat().st_size / 1e6:.0f} MB)")


# ── Image dataset ────────────────────────────────────────────────────

_IMG_ROWS = 1200
_IMG_SIZE = 32

# Source-specific pixel distributions (more distinct for clearer signal)
_SOURCE_PARAMS = {
    "zoo": {"mean": 0.50, "std": 0.30, "bias": np.array([0.00, 0.00, 0.00])},
    "safari": {"mean": 0.48, "std": 0.32, "bias": np.array([-0.03, 0.05, -0.03])},
    "reserve": {"mean": 0.28, "std": 0.28, "bias": np.array([0.05, -0.02, -0.05])},
}

# Per-class channel boost for Wasserstein signal
_CLASS_BIAS = {
    "elephant": np.array([0.05, 0.05, 0.05]),
    "lion": np.array([0.10, 0.00, 0.00]),
    "giraffe": np.array([0.00, 0.03, 0.00]),
    "zebra": np.array([0.00, 0.00, 0.10]),
}

# Per-source null rates for quality_score (makes completeness interesting)
_SOURCE_NULL_RATES = {
    "zoo": 0.02,
    "safari": 0.08,
    "reserve": 0.15,
}


def _make_synthetic_image(rng: np.random.Generator, source: str, class_name: str) -> bytes:
    params = _SOURCE_PARAMS[source]
    arr = rng.normal(params["mean"], params["std"], size=(_IMG_SIZE, _IMG_SIZE, 3))
    arr = arr.astype(np.float32)
    arr += params["bias"]
    arr += _CLASS_BIAS[class_name]
    arr = np.clip(arr, 0, 1)
    arr_uint8 = (arr * 255).astype(np.uint8)
    img = Image.fromarray(arr_uint8, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _generate_image_dataset() -> None:
    path = _OUTPUT_DIR / "samples_with_images.parquet"
    rng = np.random.default_rng(_SEED + 1)

    class_names = list(_CLASS_BIAS.keys())
    sources = list(_SOURCE_PARAMS.keys())

    sample_ids = np.arange(_IMG_ROWS, dtype=np.int64)
    chosen_classes = rng.choice(class_names, size=_IMG_ROWS)
    chosen_sources = rng.choice(sources, size=_IMG_ROWS)

    image_bytes = [_make_synthetic_image(rng, s, c) for s, c in zip(chosen_sources, chosen_classes, strict=True)]

    quality_score = rng.random(_IMG_ROWS).astype(np.float64)
    null_mask = np.zeros(_IMG_ROWS, dtype=bool)
    for source, rate in _SOURCE_NULL_RATES.items():
        null_mask |= (chosen_sources == source) & (rng.random(_IMG_ROWS) < rate)
    quality_score = pa.array(quality_score, mask=null_mask)

    data = {
        "sample_id": sample_ids,
        "class_id": np.array([class_names.index(c) for c in chosen_classes], dtype=np.int64),
        "class_name": chosen_classes,
        "source": chosen_sources,
        "quality_score": quality_score,
        "image_bytes": pa.array(image_bytes, type=pa.binary()),
    }

    pq.write_table(pa.table(data), path)
    print(f"Wrote {_IMG_ROWS:,} rows to {path}  ({path.stat().st_size / 1e3:.0f} KB)")


# ── Text dataset ─────────────────────────────────────────────────────

_TEXT_ROWS = 1000  # per split

_SUBJECTS = ["the pump", "the valve", "the conveyor", "the motor", "the operator", "the line"]
_EVENTS = ["stopped", "overheated", "leaked", "was restarted", "made a loud noise", "slowed down"]
_PLACES = ["in hall a", "near the dock", "on the night shift", "after maintenance", "during the inspection"]
_ACTIONS = ["no action needed.", "a ticket was opened.", "the part was replaced.", "the area was cleaned."]
_DRIFT_SUBJECTS = ["the sensor", "the camera", "the calibration rig"]
_DRIFT_WORDS = ["recalibrated", "firmware", "telemetry", "thermocouple"]


def _report(rng: np.random.Generator, drift: bool) -> str:
    """Return one short report; with ``drift``, sensors, calibration and new words are more frequent."""
    subjects = _SUBJECTS + (_DRIFT_SUBJECTS * 3 if drift else [])
    words = [rng.choice(subjects), rng.choice(_EVENTS), rng.choice(_PLACES)]
    if drift and rng.random() < 0.6:
        words.append(f"the {rng.choice(_DRIFT_WORDS)} was checked,")
    words.append(rng.choice(_ACTIONS))
    return " ".join(str(word) for word in words)


def _generate_text_dataset() -> None:
    path = _OUTPUT_DIR / "texts.parquet"
    rng = np.random.default_rng(_SEED + 2)
    splits = ["train", "test", "val"]
    texts = [_report(rng, drift=split == "val") for split in splits for _ in range(_TEXT_ROWS)]
    data = {
        "report_id": np.arange(len(texts), dtype=np.int64),
        "report_text": texts,
        "split": np.repeat(splits, _TEXT_ROWS),
    }
    pq.write_table(pa.table(data), path)
    print(f"Wrote {len(texts):,} rows to {path}  ({path.stat().st_size / 1e3:.0f} KB)")


# ── Embedding dataset (t-SNE examples) ──────────────────────────────

_EMBEDDING_ROWS = 2_000
_EMBEDDING_WIDTH = 16
_EMBEDDING_CLASSES = ["elephant", "lion", "giraffe", "zebra", "rhino", "hippo"]


def _generate_embedding_dataset() -> None:
    path = _OUTPUT_DIR / "embeddings.parquet"
    rng = np.random.default_rng(_SEED + 3)
    centres = rng.normal(0.0, 4.0, size=(len(_EMBEDDING_CLASSES) + 1, _EMBEDDING_WIDTH))
    classes, splits = [], []
    for split in ("train", "test", "val"):
        known = _EMBEDDING_ROWS // 2 if split == "val" else _EMBEDDING_ROWS
        classes += list(rng.choice(_EMBEDDING_CLASSES, size=known))
        classes += ["unknown"] * (_EMBEDDING_ROWS - known)
        splits += [split] * _EMBEDDING_ROWS
    index = [len(_EMBEDDING_CLASSES) if c == "unknown" else _EMBEDDING_CLASSES.index(c) for c in classes]
    vectors = (centres[index] + rng.normal(0.0, 1.0, size=(len(index), _EMBEDDING_WIDTH))).astype(np.float32)
    data = {
        "sample_id": np.arange(len(index), dtype=np.int64),
        "class_name": classes,
        "split": splits,
        "embedding": pa.FixedSizeListArray.from_arrays(pa.array(vectors.reshape(-1)), _EMBEDDING_WIDTH),
    }
    pq.write_table(pa.table(data), path)
    print(f"Wrote {len(index):,} rows to {path}  ({path.stat().st_size / 1e3:.0f} KB)")


# ── Null-free tabular dataset ────────────────────────────────────────

_TABULAR_ROWS = 100_000


def _generate_null_free_tabular_dataset() -> None:
    path = _OUTPUT_DIR / "tabular.parquet"
    rng = np.random.default_rng(_SEED + 4)
    split = rng.choice(["train", "test"], size=_TABULAR_ROWS, p=[0.7, 0.3])
    test = split == "test"

    def _beta(train: tuple[float, float], shifted: tuple[float, float]) -> np.ndarray:
        values = rng.beta(*train, size=_TABULAR_ROWS)
        values[test] = rng.beta(*shifted, size=int(test.sum()))
        return values.astype(np.float64)

    # Photometric pair: the test split is shifted (brightness mean +0.1).
    brightness = _beta((2.0, 2.0), (3.0, 2.0))  # mean 0.50 -> 0.60
    contrast = _beta((2.0, 5.0), (2.5, 4.5))  # mean 0.29 -> 0.36
    # Focus pair: same distribution in both splits.
    blur_score = _beta((0.5, 0.5), (0.5, 0.5))
    sharpness = _beta((0.8, 0.8), (0.8, 0.8))
    quality_score = _beta((0.8, 0.8), (0.8, 0.8))

    data = {
        "sample_id": np.arange(_TABULAR_ROWS, dtype=np.int64),
        "split": split,
        "brightness": brightness,
        "contrast": contrast,
        "blur_score": blur_score,
        "sharpness": sharpness,
        "quality_score": quality_score,
    }
    pq.write_table(pa.table(data), path)
    print(f"Wrote {_TABULAR_ROWS:,} rows to {path}  ({path.stat().st_size / 1e6:.1f} MB)")


# ── t-SNE map ────────────────────────────────────────────────────────

_TSNE_MAP_ROWS = 1_000


def _generate_tsne_map() -> None:
    path = _OUTPUT_DIR / "tsne_map.pkl"
    try:
        from openTSNE import TSNE
    except ImportError:
        print(f'Skipped {path}: openTSNE is not installed (pip install "dqm-ml[encoders]")')
        return
    table = pq.read_table(_OUTPUT_DIR / "embeddings.parquet", columns=["split", "embedding"])
    train = table.filter(pc.equal(table["split"], "train")).slice(0, _TSNE_MAP_ROWS)
    width = train.schema.field("embedding").type.list_size
    rows = train["embedding"].combine_chunks().flatten().to_numpy().reshape(-1, width).astype(np.float64)
    embedding = TSNE(perplexity=30, neighbors="annoy", random_state=_SEED).fit(rows)
    with path.open("wb") as handle:
        pickle.dump(embedding, handle)
    print(f"Wrote a t-SNE map of {len(rows):,} rows (width {width}) to {path}")


# ── Series dataset (PCA on time Series example) ──────────────────────

_SERIES_PER_SPLIT = {"train": 300, "test": 200}
_SERIES_POINTS = 8


def _generate_series_dataset() -> None:
    path = _OUTPUT_DIR / "series.parquet"
    rng = np.random.default_rng(_SEED + 5)
    grid = np.linspace(0.0, 1.0, _SERIES_POINTS)
    columns: dict[str, list] = {"climb_id": [], "t": [], "split": [], "duration_s": [], "altitude": [], "speed": []}
    for split, count in _SERIES_PER_SPLIT.items():
        for index in range(count):
            duration = int(rng.integers(60, 241))
            time = np.linspace(0.0, 1.0, duration)  # one step per second, as a share of the climb
            # An S-shaped climb; test climbs gain their altitude earlier (lower exponent).
            exponent = rng.uniform(0.8, 1.25) if split == "train" else rng.uniform(0.45, 0.7)
            profile = (1.0 - np.cos(np.pi * time**exponent)) / 2.0
            altitude = 3000.0 * profile + rng.normal(0.0, 30.0, duration)
            speed = 160.0 - 40.0 * profile + rng.normal(0.0, 2.0, duration)  # slower as the aircraft climbs
            # The user's preparation: resample to 8 points over the duration, then standardize each channel.
            points = []
            for channel in (altitude, speed):
                resampled = np.interp(grid, time, channel)
                points.append((resampled - resampled.mean()) / resampled.std())
            columns["climb_id"] += [f"{split}-{index:03d}"] * _SERIES_POINTS
            columns["t"] += list(range(_SERIES_POINTS))
            columns["split"] += [split] * _SERIES_POINTS
            columns["duration_s"] += [float(duration)] * _SERIES_POINTS
            columns["altitude"] += list(points[0])
            columns["speed"] += list(points[1])
    pq.write_table(pa.table(columns), path)
    print(f"Wrote {len(columns['t']):,} rows to {path}  ({path.stat().st_size / 1e3:.0f} KB)")


# ── Entry point ──────────────────────────────────────────────────────


def main() -> None:
    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _generate_tabular_dataset()
    _generate_image_dataset()
    _generate_text_dataset()
    _generate_embedding_dataset()
    _generate_null_free_tabular_dataset()
    _generate_tsne_map()
    _generate_series_dataset()


if __name__ == "__main__":
    main()
