"""End-to-end test: selection column always injected into features output.

Verifies that ``_inject_selection_column`` adds a ``selection`` column to
every row in the features output parquet, identifying which selection
produced each row.  This column is required by downstream consumers that
use ``split_by: selection``.
"""

from pathlib import Path
from typing import Any

from dqm_ml_job.cli import execute
import pyarrow.parquet as pq
import pytest


@pytest.fixture(scope="module")
def single_loader_config(output_path: Path) -> str:
    """Write a visual_features config with a single selection."""
    import yaml

    config: dict[str, Any] = {
        "compute": {"log_level": "warning", "seed": 42, "threads": 4},
        "dataloaders": {
            "loaders": [
                {
                    "name": "source_dataset",
                    "type": "parquet",
                    "path": str(output_path / "visual_features.parquet"),
                    "batch_size": 10000,
                }
            ]
        },
        "features": {
            "outputs": {
                "path": str(output_path / "selection_single_{}-{}.parquet"),
            },
            "processors": [
                {
                    "name": "visual_features",
                    "type": "image_features",
                    "columns": {"input": ["image_bytes"]},
                    "features": ["luminosity"],
                    "grayscale": True,
                    "normalize": True,
                    "histogram": {"bins": 256},
                    "laplacian_kernel": "3x3",
                }
            ],
        },
    }

    config_path = output_path / "selection_single_test.yaml"
    config_path.write_text(yaml.dump(config, default_flow_style=False))
    return str(config_path)


def test_selection_column_single_loader(
    single_loader_config: str,
    output_path: Path,
    visual_features_data: Any,
) -> None:
    """Selection column exists and contains the loader name for all rows."""
    execute(["-p", single_loader_config])

    output_file = output_path / "selection_single_source_dataset-0.parquet"
    assert output_file.exists(), f"Output parquet not found: {output_file}"

    table = pq.read_table(output_file)
    assert "selection" in table.column_names, f"'selection' column missing from output. Columns: {table.column_names}"

    dl_values = table.column("selection").to_pylist()
    assert len(dl_values) == table.num_rows
    assert all(v == "source_dataset" for v in dl_values), (
        f"Expected all values to be 'source_dataset', got: {set(dl_values)}"
    )

    output_file.unlink()


@pytest.fixture(scope="module")
def multi_loader_config(output_path: Path) -> str:
    """Write a visual_features config with two dataloaders split by source."""
    import yaml

    config: dict[str, Any] = {
        "compute": {"log_level": "warning", "seed": 42, "threads": 4},
        "dataloaders": {
            "loaders": [
                {
                    "name": "loader_a",
                    "type": "parquet",
                    "path": str(output_path / "visual_features.parquet"),
                    "batch_size": 10000,
                    "split": {"by": "source", "values": ["studio"]},
                },
                {
                    "name": "loader_b",
                    "type": "parquet",
                    "path": str(output_path / "visual_features.parquet"),
                    "batch_size": 10000,
                    "split": {"by": "source", "values": ["outdoor"]},
                },
            ]
        },
        "features": {
            "outputs": {
                "path": str(output_path / "selection_multi_{}-{}.parquet"),
            },
            "processors": [
                {
                    "name": "visual_features",
                    "type": "image_features",
                    "columns": {"input": ["image_bytes"]},
                    "features": ["luminosity"],
                    "grayscale": True,
                    "normalize": True,
                    "histogram": {"bins": 256},
                    "laplacian_kernel": "3x3",
                }
            ],
        },
    }

    config_path = output_path / "selection_multi_test.yaml"
    config_path.write_text(yaml.dump(config, default_flow_style=False))
    return str(config_path)


def test_selection_column_multi_loader(
    multi_loader_config: str,
    output_path: Path,
    visual_features_data: Any,
) -> None:
    """Selection column contains distinct loader names matching each selection."""
    execute(["-p", multi_loader_config])

    all_dl_values: list[str] = []
    output_files = sorted(output_path.glob("selection_multi_loader_*-*.parquet"))
    assert len(output_files) == 2, f"Expected 2 output files, found {len(output_files)}: {output_files}"

    for output_file in output_files:
        table = pq.read_table(output_file)
        assert "selection" in table.column_names, (
            f"'selection' column missing from {output_file.name}. Columns: {table.column_names}"
        )
        dl_values = table.column("selection").to_pylist()
        assert len(dl_values) == table.num_rows
        all_dl_values.extend(dl_values)

    dl_set = set(all_dl_values)
    assert dl_set == {"loader_a_studio", "loader_b_outdoor"}, (
        f"Expected {{'loader_a_studio', 'loader_b_outdoor'}}, got: {dl_set}"
    )

    for f in output_files:
        f.unlink()
