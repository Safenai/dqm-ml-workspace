"""End-to-end tests for per-processor metric isolation.

Runs the full job pipeline and verifies that processors never read each
other's statistics: two ``domain_gap`` processors in one job produce
exactly the numbers of the corresponding single-processor runs, and
Completeness + Representativeness in one job each keep their own
``_metadata`` in the flattened metrics output. The configuration error
for two processors generating one column is covered in ``tests/unit/job``.
"""

from pathlib import Path
from typing import Any

from dqm_ml_job.cli import execute
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tests.utils.gap_isolation import GAP_A as _GAP_A
from tests.utils.gap_isolation import GAP_B as _GAP_B
from tests.utils.gap_isolation import LOADER as _LOADER
from tests.utils.seeds import get_test_seed
import yaml


def _write_config(test_path: str, filename: str, config: dict[str, Any]) -> Path:
    """Write a job config to the generated-configs directory."""
    config_dir = Path(test_path) / "e2e" / "fixtures" / "config" / "generated"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / filename
    with config_path.open("w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    return config_path


@pytest.mark.timeout(600)
def test_two_gap_processors_match_single_processor_runs(
    test_path: str,
    output_path: Path,
    tabular_gap_data: Path,
) -> None:
    """Two domain_gap processors in one job produce their own numbers.

    Before per-processor isolation, both processors computed from
    whichever batch statistics survived the last ``update()`` — the
    joint run silently reported one processor's numbers for both.  With
    isolation, each processor's delta equals the corresponding
    single-processor run, and the delta columns carry the
    processor-name prefix.
    """

    def run(name: str, gap_processors: list[dict[str, Any]]) -> Any:
        delta_file = output_path / f"delta_gap_isolation_{name}.parquet"
        config = {
            "compute": {"log_level": "info", "progress_bar": False, "threads": 4, "seed": 42},
            "dataloaders": {"loaders": [{**_LOADER, "path": str(tabular_gap_data)}]},
            "gap": {"outputs": {"path": str(delta_file)}, "processors": gap_processors},
        }
        config_path = _write_config(test_path, f"gap_isolation_{name}.yaml", config)
        execute(["-p", str(config_path)])
        return pq.read_table(delta_file).to_pandas()

    joint = run("joint", [_GAP_A, _GAP_B])
    single_a = run("single_a", [_GAP_A])
    single_b = run("single_b", [_GAP_B])

    # Two processors configured: columns are prefixed, one row each.
    assert "gap_a_mmd_linear" in joint.columns
    assert "gap_b_mmd_linear" in joint.columns
    assert "mmd_linear" not in joint.columns
    assert len(joint) == 2
    assert set(joint["selection_source"]) == {"gap_isolation_safari"}
    assert set(joint["selection_target"]) == {"gap_isolation_reserve"}

    # Each joint value equals its own single-processor run (no collision).
    joint_a = joint["gap_a_mmd_linear"].dropna().iloc[0]
    joint_b = joint["gap_b_mmd_linear"].dropna().iloc[0]
    single_a_value = single_a["mmd_linear"].dropna().iloc[0]
    single_b_value = single_b["mmd_linear"].dropna().iloc[0]

    assert joint_a == pytest.approx(single_a_value)
    assert joint_b == pytest.approx(single_b_value)
    assert joint_a != pytest.approx(joint_b)

    # Single-processor runs keep today's unprefixed schema.
    assert "mmd_linear" in single_a.columns
    assert "gap_a_mmd_linear" not in single_a.columns


@pytest.mark.timeout(600)
def test_completeness_representativeness_keep_own_metadata(
    test_path: str,
    output_path: Path,
) -> None:
    """Completeness and Representativeness in one job keep their own ``_metadata``.

    Both processors emit a ``_metadata`` key; before isolation the merged
    ``dataset_metrics`` silently kept only the last writer's value.  The
    flattened metrics output now carries ``{processor}_metadata`` for
    each, with values equal to the corresponding single-processor runs.
    """
    rng = np.random.default_rng(get_test_seed())
    n = 500
    data = {
        "data_1": rng.normal(size=n),
        "data_2": rng.normal(size=n),
    }
    input_parquet = output_path / "metrics_isolation_input.parquet"
    pq.write_table(pa.table(data), input_parquet)

    completeness_proc = {
        "name": "completeness",
        "type": "completeness",
        "columns": {"input": ["data_1", "data_2"]},
        "include_metadata": True,
    }
    representativeness_proc = {
        "name": "representativeness",
        "type": "representativeness",
        "columns": {"input": ["data_1", "data_2"]},
    }

    def run(name: str, processors: list[dict[str, Any]]) -> Any:
        metrics_file = output_path / f"metrics_isolation_{name}.parquet"
        config = {
            "compute": {"log_level": "info", "progress_bar": False, "threads": 4, "seed": get_test_seed()},
            "dataloaders": {
                "loaders": [
                    {
                        "name": "iso_data",
                        "type": "parquet",
                        "path": str(input_parquet),
                        "batch_size": 500,
                    }
                ]
            },
            "metrics": {"outputs": {"path": str(metrics_file)}, "processors": processors},
        }
        config_path = _write_config(test_path, f"metrics_isolation_{name}.yaml", config)
        execute(["-p", str(config_path)])
        return pq.read_table(metrics_file).to_pandas()

    combined = run("combined", [completeness_proc, representativeness_proc])
    comp_only = run("completeness", [completeness_proc])
    repr_only = run("representativeness", [representativeness_proc])

    # Colliding names are prefixed; nothing is silently dropped.
    assert "_metadata" not in combined.columns
    assert "completeness_metadata" in combined.columns
    assert "representativeness_metadata" in combined.columns

    # Each value equals the corresponding single-processor run.
    assert combined["completeness_metadata"].iloc[0] == comp_only["_metadata"].iloc[0]
    assert combined["representativeness_metadata"].iloc[0] == repr_only["_metadata"].iloc[0]
