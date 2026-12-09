"""``columns.rename`` in a job configuration.

On ``image_features``, ``rename`` changes the name of a computed feature
column. Other processors accept the block and keep their own column names.
"""

import io
from pathlib import Path
from typing import Any

from dqm_ml_job.cli import execute
import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tests.utils.seeds import get_test_seed
import yaml


@pytest.fixture(scope="module")
def images_file(output_path: Path) -> Path:
    """Twelve random RGB images as JPEG bytes, with a numeric column."""
    rng = np.random.default_rng(get_test_seed())
    images = []
    for _ in range(12):
        buffer = io.BytesIO()
        pixels = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
        Image.fromarray(pixels, "RGB").save(buffer, format="JPEG")
        images.append(buffer.getvalue())
    path = output_path / "rename_images.parquet"
    table = pa.table({"image_bytes": pa.array(images, type=pa.binary()), "value": rng.normal(0.0, 1.0, 12)})
    pq.write_table(table, path)
    return path


def _run(test_path: str, name: str, config: dict[str, Any]) -> None:
    config_dir = Path(test_path) / "e2e" / "fixtures" / "config" / "generated"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / f"{name}.yaml"
    config_path.write_text(yaml.dump(config, default_flow_style=False, sort_keys=False))
    execute(["-p", str(config_path)])


def _loader(path: Path) -> dict[str, Any]:
    return {"loaders": [{"name": "images", "type": "parquet", "path": str(path), "batch_size": 5}]}


def test_rename_changes_an_image_feature_column(test_path: str, output_path: Path, images_file: Path) -> None:
    """``luminosity`` renamed to ``lum``: the output holds ``image_bytes_lum`` only."""
    features_file = output_path / "rename_features.parquet"
    features_file.unlink(missing_ok=True)
    config = {
        "dataloaders": _loader(images_file),
        "features": {
            "outputs": {"path": str(features_file)},
            "processors": [
                {
                    "name": "visual",
                    "type": "image_features",
                    "features": ["luminosity", "contrast"],
                    "columns": {"input": ["image_bytes"], "rename": [{"from": "luminosity", "to": "lum"}]},
                }
            ],
        },
    }

    _run(test_path, "columns_rename_image_features", config)

    columns = pq.read_table(features_file).column_names
    assert "image_bytes_lum" in columns
    assert "image_bytes_contrast" in columns
    assert "image_bytes_luminosity" not in columns


def test_rename_on_a_metrics_processor_keeps_metric_names(test_path: str, output_path: Path, images_file: Path) -> None:
    """``rename`` on ``representativeness`` runs and the metric columns keep their names."""
    metrics_file = output_path / "rename_metrics.parquet"
    metrics_file.unlink(missing_ok=True)
    config = {
        "dataloaders": _loader(images_file),
        "metrics": {
            "outputs": {"path": str(metrics_file)},
            "processors": [
                {
                    "name": "representativeness",
                    "type": "representativeness",
                    "metrics": ["chi-square"],
                    "columns": {"input": ["value"], "rename": [{"from": "chi-square", "to": "chi2"}]},
                }
            ],
        },
    }

    _run(test_path, "columns_rename_representativeness", config)

    columns = pq.read_table(metrics_file).column_names
    assert "value_chi-square_p_value" in columns
    assert not any("chi2" in column for column in columns)
