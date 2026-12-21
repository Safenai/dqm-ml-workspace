"""Pytest configuration and fixtures for DQM-ML tests.

This module re-exports all fixtures from tests.e2e.fixtures, tests.fixtures,
and tests.utils packages for convenient use in tests.
"""

import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest

from tests.e2e.fixtures.config import tests_config  # noqa: F401
from tests.e2e.fixtures.data import (  # noqa: F401
    batch_invariance_data,
    coco_csv,
    coco_data,
    coco_data_500,
    coco_data_real,
    completeness_data,
    diversity_data,
    domain_gap_bytes_data,
    full_story_data,
    large_tabular_data,
    normal_dist,
    not_normal_dist,
    not_uniform_dist,
    tabular_gap_data,
    uniform_dist,
    visual_features_data,
)
from tests.e2e.fixtures.jobs import (  # noqa: F401
    job_completeness,
    job_diversity,
    job_domain_gap,
    job_image_embedding,
    job_representativeness,
    job_visual_features,
)
from tests.e2e.fixtures.paths import output_path, test_path  # noqa: F401
from tests.e2e.fixtures.pipeline_data import pipeline_data  # noqa: F401
from tests.fixtures.cli_fixtures import all_classes, coco_data_dir, coco_parquet_path  # noqa: F401
from tests.fixtures.packaging_fixtures import isolated_venv, wheels_dir  # noqa: F401
from tests.fixtures.test_fixtures import mock_parquet_dataset, sample_dataframe, temp_output_path  # noqa: F401
from tests.utils.seeds import get_test_seed


@pytest.fixture(scope="session")
def test_seed() -> int:
    """Test seed from DQM_ML_TEST_SEED env var, default 42."""
    return get_test_seed()


@pytest.fixture(scope="session")
def ensure_example_data() -> None:
    """Generate the example data when any expected file is missing.

    The t-SNE map is expected only when openTSNE is installed: the generator
    skips it otherwise.
    """
    expected = ["large_test_2m.parquet", "tabular.parquet", "series.parquet"]
    if importlib.util.find_spec("openTSNE") is not None:
        expected.append("tsne_map.pkl")
    if any(not (Path("examples/data") / name).exists() for name in expected):
        subprocess.run(
            [sys.executable, "examples/script/generate_data.py"],
            check=True,
        )
