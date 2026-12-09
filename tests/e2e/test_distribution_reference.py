"""End-to-end tests for the ``distribution`` metrics processor output.

The ``distribution`` processor computes histograms; the job writes them to
``metrics.outputs`` as ``{column}_hist_*`` columns.

E1: one selection with two columns.
E8: a gap processor next to a distribution processor: only visible keys written, deltas unchanged.
E9: explicit edges in run 1 become the custom representativeness reference of run 2.
The configuration errors are covered in ``tests/unit/job``.
"""

from pathlib import Path
from typing import Any

from dqm_ml_job.cli import execute
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tests.utils.distribution_reference import COMPUTE, loader, producer, write_reference_data, write_target_data
from tests.utils.vector_columns import with_vector
import yaml


@pytest.fixture(scope="module")
def reference_data(output_path: Path) -> Path:
    """Write a small two-column dataset with some nulls and out-of-range values."""
    return write_reference_data(output_path / "distribution_reference_data.parquet")


def _write_config(test_path: str, filename: str, config: dict[str, Any]) -> Path:
    """Write a job config to the generated-configs directory."""
    config_dir = Path(test_path) / "e2e" / "fixtures" / "config" / "generated"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / filename
    with config_path.open("w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    return config_path


def test_e1_run1_writes_histograms_to_metrics(test_path: str, output_path: Path, reference_data: Path) -> None:
    """E1: the metrics file holds the histogram keys per column; counts match valid values; no internal key."""
    metrics_file = output_path / "e1_distribution_metrics.parquet"
    config = {
        "compute": COMPUTE,
        "dataloaders": {
            "loaders": [{"name": "ref", "type": "parquet", "path": str(reference_data), "batch_size": 700}]
        },
        "metrics": {"outputs": {"path": str(metrics_file)}, "processors": [producer()]},
    }
    execute(["-p", str(_write_config(test_path, "distribution_e1.yaml", config))])

    source = pq.read_table(reference_data)
    valid = {col: source.column(col).drop_null().length() for col in ("age", "income")}

    (row,) = pq.read_table(metrics_file).to_pylist()
    assert row["selection"] == "ref"
    for col in ("age", "income"):
        assert row[f"{col}_count"] == valid[col]
        assert len(row[f"{col}_hist_edges"]) == 21
        assert len(row[f"{col}_hist_counts"]) == 20
        assert sum(row[f"{col}_hist_counts"]) == valid[col]
    # age ~ N(45, 12) has mass outside [18, 80]: clipped and counted
    assert row["age_hist_underflow"] > 0
    assert row["income_hist_underflow"] == row["income_hist_overflow"] == 0
    assert not any(name.startswith("__") for name in row)
    assert not list(output_path.glob("**/reference_hist*.parquet"))


@pytest.fixture(scope="module")
def target_data(output_path: Path) -> Path:
    """Write a two-selection target: ``same`` (reference distributions) and ``shifted`` (age + 12)."""
    return write_target_data(output_path / "distribution_target_data.parquet")


# --- Metrics file shape next to gap processors -----------------------------

_GAP_PROCESSORS = [
    {"name": f"gap_{metric}", "type": "domain_gap", "columns": {"input": ["embedding"]}, "distance": {"metric": metric}}
    for metric in ("mmd_linear", "fid", "cmd")
]


def _gap_run(test_path: str, tag: str, target_data: Path, output_path: Path, with_distribution: bool) -> pa.Table:
    """Run the gap processors on the two target selections, with or without a distribution processor."""
    gap_data = output_path / "target_embedding.parquet"
    pq.write_table(with_vector(pq.read_table(target_data), ["age", "income"], "embedding", normalize="l2"), gap_data)
    delta_file = output_path / f"{tag}_delta.parquet"
    config: dict[str, Any] = {
        "compute": COMPUTE,
        "dataloaders": {"loaders": [loader("target", gap_data, split=True)]},
        "gap": {"outputs": {"path": str(delta_file)}, "processors": _GAP_PROCESSORS},
    }
    if with_distribution:
        config["metrics"] = {
            "outputs": {"path": str(output_path / f"{tag}_metrics.parquet")},
            "processors": [producer()],
        }
    execute(["-p", str(_write_config(test_path, f"distribution_{tag}.yaml", config))])
    return pq.read_table(delta_file)


def test_e8_gap_totals_stay_internal(test_path: str, output_path: Path, target_data: Path) -> None:
    """E8: next to gap processors, the metrics file holds the histograms and the gap counts only; deltas unchanged."""
    with_hist = _gap_run(test_path, "e8_with", target_data, output_path, with_distribution=True)
    without = _gap_run(test_path, "e8_without", target_data, output_path, with_distribution=False)

    columns = pq.read_table(output_path / "e8_with_metrics.parquet").column_names
    for col in ("age", "income"):
        assert {f"{col}_hist_edges", f"{col}_hist_counts", f"{col}_hist_underflow", f"{col}_hist_overflow"} <= set(
            columns
        )
    # sample counts stay visible: count for mmd_linear and fid, cmd_{column}_n for cmd
    assert {"gap_mmd_linear_count", "gap_fid_count", "cmd_embedding_n"} <= set(columns)
    internal = [c for c in columns if c.startswith("__") or "sum" in c or "outer" in c]
    assert internal == []
    assert [c for c in columns if c.endswith("hist_counts")] == ["age_hist_counts", "income_hist_counts"]

    assert {"gap_mmd_linear_mmd_linear", "gap_fid_fid", "gap_cmd_cmd"} <= set(with_hist.column_names)
    assert with_hist.to_pylist() == without.to_pylist()


AGE_GROUPS = [18.0, 30.0, 40.0, 50.0, 60.0, 80.0]
"""Uneven age groups given as explicit edges."""


def test_e9_explicit_edges_reference_for_representativeness(
    test_path: str, output_path: Path, reference_data: Path, target_data: Path
) -> None:
    """E9: run 1 counts ``age`` on explicit edges; its edges and counts are the custom reference of run 2.

    The ``same`` selection follows the reference on the age groups, the
    ``shifted`` one (age + 12) does not.
    """
    metrics_file = output_path / "e9_distribution_metrics.parquet"
    run1_processor = producer()
    run1_processor["histogram"]["ranges"][0] = {"column": "age", "edges": AGE_GROUPS}
    run1 = {
        "compute": COMPUTE,
        "dataloaders": {"loaders": [loader("ref", reference_data)]},
        "metrics": {"outputs": {"path": str(metrics_file)}, "processors": [run1_processor]},
    }
    execute(["-p", str(_write_config(test_path, "distribution_e9_run1.yaml", run1))])

    (row,) = pq.read_table(metrics_file).to_pylist()
    assert row["age_hist_edges"] == AGE_GROUPS
    assert len(row["age_hist_counts"]) == len(AGE_GROUPS) - 1
    assert len(row["income_hist_counts"]) == 20
    assert sum(row["age_hist_proportions"]) == pytest.approx(1.0)

    reference = [{"column": "age", "edges": row["age_hist_edges"], "counts": row["age_hist_counts"]}]
    conformance_file = output_path / "e9_conformance.parquet"
    run2 = {
        "compute": COMPUTE,
        "dataloaders": {"loaders": [loader("target", target_data, split=True)]},
        "metrics": {
            "outputs": {"path": str(conformance_file)},
            "processors": [
                {
                    "name": "conformance",
                    "type": "representativeness",
                    "columns": {"input": ["age"]},
                    "distribution": "custom",
                    "reference": reference,
                }
            ],
        },
    }
    execute(["-p", str(_write_config(test_path, "distribution_e9_run2.yaml", run2))])

    rows = {r["selection"]: r for r in pq.read_table(conformance_file).to_pylist()}
    (same,) = [r for name, r in rows.items() if name.endswith("same")]
    (shifted,) = [r for name, r in rows.items() if name.endswith("shifted")]
    assert same["age_chi-square_interpretation"] == "follows_distribution"
    assert shifted["age_chi-square_interpretation"] == "does_not_follow_distribution"
