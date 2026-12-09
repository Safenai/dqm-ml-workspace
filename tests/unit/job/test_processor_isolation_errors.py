"""Configuration error of features processors generating the same column.

Two features processors writing the same output column would overwrite
each other's column; the job rejects the configuration before running,
naming both processors and the column.
"""

from pathlib import Path

from dqm_ml_job.cli import run
import pytest
from tests.utils.images import jpeg_bytes, write_images_parquet


def test_duplicate_generated_features_error_at_config_time(tmp_path: Path) -> None:
    """Two features processors emitting the same column fail with guidance.

    Two ``image_features`` processors computing ``luminosity`` on the same
    image column both write ``image_bytes_luminosity``; the job rejects the
    config up front, naming both processors and the column.
    """
    data = write_images_parquet(tmp_path / "images.parquet", [jpeg_bytes(seed) for seed in range(4)])
    features = {"type": "image_features", "columns": {"input": ["image_bytes"]}, "features": ["luminosity"]}
    config = {
        "compute": {"log_level": "info", "progress_bar": False},
        "dataloaders": {"loaders": [{"name": "images", "type": "parquet", "path": str(data)}]},
        "features": {"processors": [{"name": "light_a", **features}, {"name": "light_b", **features}]},
    }

    with pytest.raises(ValueError, match="'light_a' and 'light_b' both generate the column 'image_bytes_luminosity'"):
        run(config)
