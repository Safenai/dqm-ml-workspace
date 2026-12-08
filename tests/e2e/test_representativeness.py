"""End-to-end tests for the representativeness metric processor.

This module contains tests that verify the representativeness metric processor
correctly evaluates distribution representativeness using various statistical tests.
"""

import json
from pathlib import Path
import shlex
from timeit import default_timer as timer
from typing import Any

from dqm_ml_job.cli import execute
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tests.utils.seeds import get_test_seed
import yaml


@pytest.mark.parametrize(
    "test_name",
    [
        "representativeness_not_normal_distribution",
        "representativeness_not_uniform_distribution",
        "representativeness_batch",
        "representativeness_normal_distribution",
        "representativeness_uniform_distribution",
        "representativeness_normal_distribution_custom_interpretations",
        "representativeness_normal_distribution_shannon_threshold",
    ],
)
def test_representativeness(
    tests_config: Any,
    output_path: Path,
    test_name: str,
    job_representativeness: Any,
) -> None:
    """Test representativeness metric for various distributions.

    Args:
        tests_config: Test configuration with expected scores and tolerances.
        output_path: Path to write test outputs.
        test_name: Name of the test configuration to run.
        job_representativeness: Fixture that generates the test job configuration.
    """
    command = f"-p tests/e2e/fixtures/config/generated/{test_name}.yaml"

    start = timer()
    execute(shlex.split(command))
    end = timer()
    print(f"Execution time: {end - start}")

    test_key = "representativeness_normal_distribution" if test_name == "representativeness_batch" else test_name

    # load test configuration

    expected_scores = tests_config[test_key]["expected_scores"]
    epsilons = tests_config[test_key]["params"]["tolerances"]
    col_names = tests_config[test_key]["params"]["columns_names"]
    metrics = tests_config[test_key]["params"]["metrics"]
    value_names = tests_config[test_key]["params"]["value_names"]
    thresholds = tests_config[test_key]["params"]["thresholds"]
    interpretations = tests_config[test_key]["params"]["interpretations"]

    # # Compare representativeness metrics with expected values
    output_filename = f"metrics_{test_name}_-.parquet"

    error_messages = []
    for col in col_names:
        for metric, epsilon, value, threshold, interpretation in zip(
            metrics, epsilons, value_names, thresholds, interpretations, strict=True
        ):
            expected_score = expected_scores[metric]

            print("**************************")
            print(f"{metric} - {col}")

            column_value = col + "_" + metric + "_" + value
            column_interpretation = col + "_" + metric + "_interpretation"

            table = pq.read_table(Path(output_path) / output_filename)

            # Filter for source_dataset row in selection_source column
            df = table.to_pandas()
            source_row = df[df["selection"] == "source_dataset"]

            computed_score = source_row[column_value].tolist()[0]
            expected_score = expected_score[col]

            print(f"computed_score = {computed_score}")

            expected_interpretation = interpretation[0] if computed_score >= threshold else interpretation[1]
            computed_interpretation = source_row[column_interpretation].tolist()[0]

            if metric not in ["kolmogorov-smirnov", "chi-square"] and computed_score != pytest.approx(
                expected_score, abs=epsilon
            ):
                error_msg = (
                    f"For {column_value}, the distance between computed value : {computed_score}"
                    f" and expected one ---> {expected_score} is greater than the accepted tolerance {epsilon}"
                )
                error_messages.append(error_msg)
            if computed_interpretation != expected_interpretation:
                error_msg = (
                    f"For {column_interpretation}, the interpretation differs"
                    f" between computed: {computed_interpretation}"
                    f" and expected one ---> {expected_interpretation}"
                )
                error_messages.append(error_msg)

    assert error_messages == []


def test_custom_reference_inline(tmp_path: Path) -> None:
    """``distribution: custom`` with ``reference:`` written in the YAML, ``metrics`` left out.

    The reference histograms are counted on reference rows; a fresh draw of
    the same distributions follows them, a shifted draw does not.
    """
    rng = np.random.default_rng(get_test_seed())
    edges = np.linspace(0.0, 10.0, 11)
    reference_rows = {"a": rng.normal(5.0, 1.5, 5000).clip(0.0, 10.0), "b": rng.uniform(0.0, 10.0, 5000)}
    reference = [
        {"column": c, "edges": edges.tolist(), "counts": np.histogram(v, bins=edges)[0].tolist()}
        for c, v in reference_rows.items()
    ]
    n = 2000
    same = {"a": rng.normal(5.0, 1.5, n).clip(0.0, 10.0), "b": rng.uniform(0.0, 10.0, n)}
    shifted = {"a": (rng.normal(5.0, 1.5, n) + 2.0).clip(0.0, 10.0), "b": rng.uniform(0.0, 10.0, n)}
    loaders = []
    for name, values in (("same", same), ("shifted", shifted)):
        path = tmp_path / f"{name}.parquet"
        pq.write_table(pa.table({"id": list(range(n)), **values}), path)
        loaders.append({"name": name, "type": "parquet", "path": str(path), "id_column": "id"})
    out = tmp_path / "metrics.parquet"
    config = {
        "compute": {"progress_bar": False, "seed": 42},
        "dataloaders": {"loaders": loaders},
        "metrics": {
            "outputs": {"path": str(out)},
            "processors": [
                {
                    "name": "conformance",
                    "type": "representativeness",
                    "columns": {"input": ["a", "b"]},
                    "distribution": "custom",
                    "reference": reference,
                }
            ],
        },
    }
    config_path = tmp_path / "custom.yaml"
    config_path.write_text(yaml.safe_dump(config))

    execute(["-p", str(config_path)])

    rows = {r["selection"]: r for r in pq.read_table(out).to_pylist()}
    for col in ("a", "b"):
        for metric in ("chi-square_p_value", "grte_grte_value", "shannon-entropy_entropy"):
            assert f"{col}_{metric}" in rows["same"]
    assert not [k for k in rows["same"] if "kolmogorov-smirnov" in k]
    assert rows["same"]["a_chi-square_interpretation"] == "follows_distribution"
    assert rows["shifted"]["a_chi-square_interpretation"] == "does_not_follow_distribution"
    assert json.loads(rows["same"]["_metadata"])["reference"]["source"] == "configuration"
