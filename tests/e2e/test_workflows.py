"""Realistic workflows, each run end to end through the CLI from a YAML file.

Each test writes the configuration a user would write for one data quality
need, runs it with ``dqm-ml -p``, and checks what it is for: the outputs are
there, the values are finite, and they move in the known direction where
there is one (identical selections give a smaller gap than shifted ones).

- Images listed in a CSV file, read through ``decoders``.
- Traceable features: the features output joins back to the input on the
  loader ``id_column``.
- Real-world images: corrupt and undecodable images under ``errors``
  policies and ``max_failure_rate``.
- Large dataset settings: small loader batches, ``image_features``
  ``batch_size``, ``compute.threads``, ``max_memory`` and CSV chunking give
  the results of the default settings.
- Tabular drift on a narrow embedding read from the data (below the 64 dimensions of
  ``wasserstein_1d``): ``mmd_linear``, ``cmd``, ``klmvn_diag``,
  ``wasserstein_1d``.
- Train vs test gap on image embeddings with ``features.compute.device``
  set and the gap on the root device: ``mmd_rbf`` and ``pad``.
- Representativeness with ``uniform``, ``per_batch`` and ``user_provided``.
"""

import math
from pathlib import Path
import shlex
from typing import Any

from dqm_ml_job.cli import execute
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tests.utils.seeds import get_test_seed
from tests.utils.vector_columns import with_vector
import yaml

IMAGES = Path("examples/data/samples_with_images.parquet")
EMBEDDINGS = Path("examples/data/embeddings.parquet")
COMPUTE = {"progress_bar": False, "seed": 42}
VISUAL = ["luminosity", "contrast", "blur", "entropy"]

pytestmark = pytest.mark.timeout(600)


def _run(test_path: str, name: str, config: dict[str, Any]) -> None:
    """Write ``config`` as ``workflow_<name>.yaml`` and run it through the CLI."""
    folder = Path(test_path) / "e2e" / "fixtures" / "config" / "generated"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"workflow_{name}.yaml"
    path.write_text(yaml.dump(config, default_flow_style=False, sort_keys=False))
    execute(shlex.split(f"-p {path}"))


def _rows(pattern: Path) -> list[dict[str, Any]]:
    """Every row of the parquet files matching ``pattern`` (``*`` allowed in the name)."""
    files = sorted(pattern.parent.glob(pattern.name))
    assert files, f"no output matches {pattern}"
    return [row for f in files for row in pq.read_table(f).to_pylist()]


def _by_id(rows: list[dict[str, Any]], id_column: str) -> dict[Any, dict[str, Any]]:
    keyed = {row[id_column]: row for row in rows}
    assert len(keyed) == len(rows), "an id appears more than once"
    return keyed


def _gaps(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """The gap output by (source, target) pair, every processor's values merged."""
    pairs: dict[tuple[str, str], dict[str, Any]] = {}
    for row in pq.read_table(path).to_pylist():
        values = pairs.setdefault((row["selection_source"], row["selection_target"]), {})
        values.update({k: v for k, v in row.items() if v is not None})
    return pairs


def _images(n: int) -> pa.Table:
    return pq.read_table(IMAGES).slice(0, n)


def _visual(name: str = "visual", **settings: Any) -> dict[str, Any]:
    return {
        "name": name,
        "type": "image_features",
        "features": VISUAL,
        "columns": {"input": ["image_bytes"]},
        **settings,
    }


def _image_loader(path: Path, **settings: Any) -> dict[str, Any]:
    return {"name": "images", "type": "parquet", "path": str(path), "id_column": "sample_id", **settings}


def test_images_listed_in_a_csv(test_path: str, tmp_path: Path) -> None:
    """Images read from files listed in a CSV give the features of the same images read from parquet bytes."""
    table = _images(120)
    folder = tmp_path / "images"
    folder.mkdir()
    names = []
    for sample_id, data in zip(table["sample_id"].to_pylist(), table["image_bytes"].to_pylist(), strict=True):
        names.append(f"{sample_id}.png")
        (folder / names[-1]).write_bytes(data)
    listing = table.select(["sample_id", "class_name", "quality_score"]).append_column("image_path", pa.array(names))
    csv = tmp_path / "images.csv"
    listing.to_pandas().to_csv(csv, index=False)
    parquet = tmp_path / "images.parquet"
    pq.write_table(table, parquet)

    by_path = {**_visual(), "columns": {"input": ["image_path"]}}
    csv_loader = {
        "name": "listed",
        "type": "csv",
        "path": str(csv),
        "id_column": "sample_id",
        "batch_size": 50,
        "decoders": [{"column": "image_path", "type": "image", "prefix": str(folder)}],
    }
    _run(
        test_path,
        "csv_images",
        {
            "compute": COMPUTE,
            "dataloaders": {"loaders": [csv_loader]},
            "features": {
                "outputs": {"path": str(tmp_path / "csv_features.parquet"), "include": ["class_name"]},
                "processors": [by_path],
            },
            "metrics": {
                "outputs": {"path": str(tmp_path / "csv_metrics.parquet")},
                "processors": [
                    {"name": "complete", "type": "completeness", "columns": {"input": ["image_path_*", "class_name"]}}
                ],
            },
        },
    )
    _run(
        test_path,
        "parquet_images",
        {
            "compute": COMPUTE,
            "dataloaders": {"loaders": [_image_loader(parquet)]},
            "features": {"outputs": {"path": str(tmp_path / "bytes_features.parquet")}, "processors": [_visual()]},
        },
    )

    listed = _by_id(_rows(tmp_path / "csv_features.parquet"), "sample_id")
    from_bytes = _by_id(_rows(tmp_path / "bytes_features.parquet"), "sample_id")
    assert listed.keys() == from_bytes.keys() == set(table["sample_id"].to_pylist())
    for sample_id, row in listed.items():
        for feature in VISUAL:
            assert row[f"image_path_{feature}"] == pytest.approx(from_bytes[sample_id][f"image_bytes_{feature}"])
    completeness = _rows(tmp_path / "csv_metrics.parquet")[0]
    scores = {k: v for k, v in completeness.items() if k.startswith("completeness_")}
    assert len(scores) == len(VISUAL) + 2
    assert set(scores.values()) == {1.0}


def test_traceable_features(test_path: str, tmp_path: Path) -> None:
    """Split by source, the features output holds every input id once, with its own row's values."""
    table = _images(300)
    data = tmp_path / "images.parquet"
    pq.write_table(table, data)
    loader = _image_loader(data, split={"by": "source", "values": ["safari", "reserve", "zoo"]}, batch_size=64)
    _run(
        test_path,
        "traceable",
        {
            "compute": COMPUTE,
            "dataloaders": {"loaders": [loader]},
            "features": {
                "outputs": {"path": str(tmp_path / "features_{}-{}.parquet"), "include": ["class_name", "source"]},
                "processors": [_visual()],
            },
        },
    )

    out = _by_id(_rows(tmp_path / "features_*.parquet"), "sample_id")
    source = _by_id(table.select(["sample_id", "class_name", "source"]).to_pylist(), "sample_id")
    assert out.keys() == source.keys()
    for sample_id, row in out.items():
        assert (row["class_name"], row["source"]) == (source[sample_id]["class_name"], source[sample_id]["source"])
        assert row["selection"] == f"images_{source[sample_id]['source']}"
    metadata = pq.read_schema(next(tmp_path.glob("features_*.parquet"))).metadata
    assert b"sample_id" in metadata[b"dqm_ml.id_columns"]


def _broken_images(path: Path) -> set[int]:
    """100 images, 5 truncated and 3 that are no image; returns the ids of the broken ones."""
    table = _images(100)
    images = table["image_bytes"].to_pylist()
    broken = {}
    for i in range(5):
        broken[i * 10] = images[i * 10][: len(images[i * 10]) // 3]
    for i in range(3):
        broken[i * 10 + 5] = b"not an image"
    images = [broken.get(i, image) for i, image in enumerate(images)]
    table = table.set_column(table.schema.get_field_index("image_bytes"), "image_bytes", pa.array(images, pa.binary()))
    pq.write_table(table, path)
    ids = table["sample_id"].to_pylist()
    return {ids[i] for i in broken}


def test_real_world_images(test_path: str, tmp_path: Path) -> None:
    """8% broken images: tolerated under a 10% failure rate (null features), stop the job under 5%."""
    data = tmp_path / "images.parquet"
    broken = _broken_images(data)
    errors = {
        "max_failure_rate": 0.1,
        "images": {"on_decode_failure": "silent_fail", "on_unsupported_format": "silent_fail"},
    }

    def config(out: Path, rate: float) -> dict[str, Any]:
        return {
            "compute": COMPUTE,
            "errors": {**errors, "max_failure_rate": rate},
            "dataloaders": {"loaders": [_image_loader(data)]},
            "features": {"outputs": {"path": str(out)}, "processors": [_visual()]},
        }

    _run(test_path, "broken_images", config(tmp_path / "tolerated.parquet", 0.1))

    rows = _by_id(_rows(tmp_path / "tolerated.parquet"), "sample_id")
    assert len(rows) == 100
    for sample_id, row in rows.items():
        values = [row[f"image_bytes_{feature}"] for feature in VISUAL]
        if sample_id in broken:
            assert all(v is None or math.isnan(v) for v in values), sample_id
        else:
            assert all(v is not None and math.isfinite(v) for v in values), sample_id

    job_config = config(tmp_path / "strict.parquet", 0.05)
    with pytest.raises(RuntimeError, match=r"exceeds max 5\.0%"):
        _run(test_path, "broken_images_strict", job_config)


def test_large_dataset_settings(test_path: str, tmp_path: Path) -> None:
    """Small batches, a thread cap and a small ``max_memory`` give the results of the defaults, in several files."""
    table = _images(240)
    data = tmp_path / "images.parquet"
    pq.write_table(table, data)
    csv = tmp_path / "tabular.csv"
    table.select(["sample_id", "class_name", "source", "quality_score"]).to_pandas().to_csv(csv, index=False)
    diversity = {"name": "div", "type": "diversity", "columns": {"input": ["class_name", "source"]}}

    def config(name: str, loader_batch: int, **settings: Any) -> dict[str, Any]:
        csv_loader = {
            "name": "table",
            "type": "csv",
            "path": str(csv),
            "id_column": "sample_id",
            "batch_size": loader_batch,
        }
        return {
            "compute": {**COMPUTE, **settings.get("compute", {})},
            "errors": {"tabular": {"on_missing_column": "silent_fail"}},  # the CSV has no image column
            "dataloaders": {"loaders": [_image_loader(data, batch_size=loader_batch), csv_loader]},
            "features": {
                "outputs": {"path": str(tmp_path / f"{name}_{{}}-{{}}.parquet"), "include": ["class_name"]},
                "processors": [_visual(**settings.get("visual", {}))],
            },
            "metrics": {"outputs": {"path": str(tmp_path / f"{name}_metrics.parquet")}, "processors": [diversity]},
        }

    _run(test_path, "default_settings", config("default", 10_000))
    _run(
        test_path,
        "large_settings",
        config("large", 40, compute={"threads": 2, "max_memory": "2KB"}, visual={"batch_size": 16}),
    )

    default = _by_id(_rows(tmp_path / "default_images-*.parquet"), "sample_id")
    large = _by_id(_rows(tmp_path / "large_images-*.parquet"), "sample_id")
    assert len(list(tmp_path.glob("large_images-*.parquet"))) > len(list(tmp_path.glob("default_images-*.parquet")))
    assert large.keys() == default.keys()
    for sample_id, row in large.items():
        for feature in VISUAL:
            key = f"image_bytes_{feature}"
            assert row[key] == pytest.approx(default[sample_id][key]), (sample_id, feature)
    metrics = {name: _rows(tmp_path / f"{name}_metrics.parquet") for name in ("default", "large")}
    assert [r for r in metrics["large"] if r["selection"] == "table"] == pytest.approx(
        [r for r in metrics["default"] if r["selection"] == "table"]
    )


@pytest.fixture(scope="module")
def drift_data(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Four numeric columns and their vector ``emb``; parts ``a``, ``b`` from one distribution, ``c`` shifted by 1."""
    rng = np.random.default_rng(get_test_seed())
    n = 300
    columns = {f"x{i}": np.concatenate([rng.normal(0, 1, 2 * n), rng.normal(1, 1, n)]) for i in range(4)}
    path = tmp_path_factory.mktemp("drift") / "drift.parquet"
    table = pa.table({"id": range(3 * n), "part": ["a"] * n + ["b"] * n + ["c"] * n, **columns})
    pq.write_table(with_vector(table, list(columns), "emb"), path)
    return path


def test_tabular_drift_on_a_narrow_embedding(test_path: str, tmp_path: Path, drift_data: Path) -> None:
    """Every metric scores the shifted part farther than the same-distribution part; ``wasserstein_1d`` uses 4 dims."""
    metrics = ["mmd_linear", "cmd", "klmvn_diag", "wasserstein_1d"]
    loader = {
        "name": "d",
        "type": "parquet",
        "path": str(drift_data),
        "id_column": "id",
        "split": {"by": "part", "values": ["a", "b", "c"]},
    }
    gaps = [
        {"name": m, "type": "domain_gap", "columns": {"input": ["emb"]}, "distance": {"metric": m}} for m in metrics
    ]
    out = tmp_path / "gap.parquet"
    _run(
        test_path,
        "tabular_drift",
        {
            "compute": COMPUTE,
            "dataloaders": {"loaders": [loader]},
            "gap": {"outputs": {"path": str(out)}, "processors": gaps},
        },
    )

    pairs = _gaps(out)
    same, shifted = pairs[("d_a", "d_b")], pairs[("d_a", "d_c")]
    for metric in metrics:
        key = f"{metric}_{metric}"
        assert math.isfinite(same[key]), metric
        assert math.isfinite(shifted[key]), metric
        assert abs(shifted[key]) > abs(same[key]), metric
    assert same["wasserstein_1d_wasserstein_1d_dims"] == 4


def test_train_vs_test_gap_on_image_embeddings(test_path: str, tmp_path: Path) -> None:
    """Embeddings on ``features.compute.device: cpu``, the gap on the root device: finite ``mmd_rbf`` and ``pad``."""
    table = _images(240)
    data = tmp_path / "images.parquet"
    pq.write_table(table, data)
    loader = _image_loader(data, split={"by": "source", "values": ["safari", "reserve"]}, batch_size=64)
    embed = {
        "name": "embed",
        "type": "features_embeddings",
        "columns": {"input": ["image_bytes"]},
        "model": {"arch": "resnet18", "n_layer_feature": -2},
        "infer": {"batch_size": 32, "width": 224, "height": 224},
    }
    gaps = [
        {"name": m, "type": "domain_gap", "columns": {"input": ["image_bytes_embedding"]}, "distance": {"metric": m}}
        for m in ("mmd_rbf", "pad")
    ]
    out = tmp_path / "gap.parquet"
    _run(
        test_path,
        "image_gap_devices",
        {
            "compute": {**COMPUTE, "device": "auto"},
            "dataloaders": {"loaders": [loader]},
            "features": {"compute": {"device": "cpu"}, "processors": [embed]},
            "gap": {"outputs": {"path": str(out)}, "processors": gaps},
        },
    )

    values = _gaps(out)[("images_safari", "images_reserve")]
    assert math.isfinite(values["mmd_rbf_mmd_rbf"])
    assert values["mmd_rbf_mmd_rbf"] >= 0
    assert 0.0 <= values["pad_pad"] <= 2.0


def test_uniform_per_batch_and_user_provided_representativeness(test_path: str, tmp_path: Path) -> None:
    """Each mode scores data drawn from its target above data that is not."""
    rng = np.random.default_rng(get_test_seed())
    batches, size = 4, 500
    n = batches * size
    shifting = np.concatenate([rng.normal(5 * b, 1, size) for b in range(batches)])
    table = {
        "id": range(n),
        "flat": rng.uniform(0, 10, n),
        "peaked": rng.exponential(1.0, n),
        "shifting": shifting,
        "skewed_shifting": np.concatenate([5 * b + rng.exponential(1.0, size) for b in range(batches)]),
        "standard": rng.normal(2.0, 0.5, n),
        "off_target": rng.normal(2.5, 0.5, n),
    }
    data = tmp_path / "data.parquet"
    pq.write_table(pa.table(table), data)

    def repr_processor(name: str, columns: list[str], **settings: Any) -> dict[str, Any]:
        return {
            "name": name,
            "type": "representativeness",
            "columns": {"input": columns},
            "metrics": ["chi-square", "grte"],
            **settings,
        }

    processors = [
        repr_processor("uniform", ["flat", "peaked"], distribution="uniform"),
        repr_processor(
            "per_batch", ["shifting", "skewed_shifting"], distribution="normal", mean_std_estimation="per_batch"
        ),
        repr_processor(
            "given",
            ["standard", "off_target"],
            distribution="normal",
            mean_std_estimation="user_provided",
            distribution_params=[
                {"column": "standard", "mean": 2.0, "std": 0.5},
                {"column": "off_target", "mean": 2.0, "std": 0.5},
            ],
        ),
    ]
    out = tmp_path / "metrics.parquet"
    loader = {"name": "d", "type": "parquet", "path": str(data), "id_column": "id", "batch_size": size}
    _run(
        test_path,
        "representativeness_modes",
        {
            "compute": COMPUTE,
            "dataloaders": {"loaders": [loader]},
            "metrics": {"outputs": {"path": str(out)}, "processors": processors},
        },
    )

    rows = pq.read_table(out).to_pylist()
    row = {k: v for r in rows for k, v in r.items() if v is not None}
    for good, bad in (("flat", "peaked"), ("shifting", "skewed_shifting"), ("standard", "off_target")):
        assert row[f"{good}_chi-square_p_value"] > row[f"{bad}_chi-square_p_value"], (good, bad)
    assert row["flat_grte_grte_value"] > row["peaked_grte_grte_value"]
    assert row["shifting_chi-square_interpretation"] == "follows_distribution"
